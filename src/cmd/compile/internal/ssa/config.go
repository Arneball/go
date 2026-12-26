// Copyright 2015 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/abi"
	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/ssa/ssabase"
	"cmd/compile/internal/ssa/ssaop"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"cmd/internal/src"
	"math"
	"sync"
)

type (
	BlockRewriter func(*Block) bool
	ValueRewriter func(*Value) bool
)

// A Config holds readonly compilation information.
// It is created once, early during compilation,
// and shared across all compilations.
type Config struct {
	Arch           string // "amd64", etc.
	PtrSize        int64  // 4 or 8; copy of cmd/internal/sys.Arch.PtrSize
	RegSize        int64  // 4 or 8; copy of cmd/internal/sys.Arch.RegSize
	Types          Types
	LowerBlock     BlockRewriter      // block lowering function, first round
	LowerValue     ValueRewriter      // value lowering function, first round
	LateLowerBlock BlockRewriter      // block lowering function that needs to be run after the first round; only used on some architectures
	LateLowerValue ValueRewriter      // value lowering function that needs to be run after the first round; only used on some architectures
	SplitLoad      ValueRewriter      // function for splitting merged load ops; only used on some architectures
	Registers      []ssabase.Register // machine registers
	GpRegMask      ssaop.RegMask      // general purpose integer register mask
	FpRegMask      ssaop.RegMask      // floating point register mask
	Fp32RegMask    ssaop.RegMask      // floating point register mask
	Fp64RegMask    ssaop.RegMask      // floating point register mask
	SimdRegMask    ssaop.RegMask      // simd register mask; may be same as fpRegMask
	SimdMaskReg    ssaop.RegMask      // simd mask (predicate) register mask; empty if the arch has none
	// SpecialRegMask is the set of registers that are allocatable only where
	// an operation's register mask names them explicitly. The register allocator
	// must not place a value in one of these merely because of its type.
	SpecialRegMask ssaop.RegMask
	IntParamRegs   []int8         // register numbers of integer param (in/out) registers
	FloatParamRegs []int8         // register numbers of floating param (in/out) registers
	ABI1           *abi.ABIConfig // "ABIInternal" under development // TODO change comment when this becomes current
	ABI0           *abi.ABIConfig
	FPReg          int8      // register number of frame pointer, -1 if not used
	LinkReg        int8      // register number of link register if it is a general purpose register, -1 if not used
	HasGReg        bool      // has hardware g register
	Ctxt           *obj.Link // Generic arch information
	Optimize       bool      // Do optimization
	SoftFloat      bool      //
	Race           bool      // race detector enabled
	BigEndian      bool      //
	UnalignedOK    bool      // Unaligned loads/stores are ok
	HaveBswap64    bool      // architecture implements Bswap64
	HaveBswap32    bool      // architecture implements Bswap32
	HaveBswap16    bool      // architecture implements Bswap16
	HaveCondSelect bool      // architecture implements CondSelect

	// mulRecipes[x] = how to build v * x from v.
	// It is built on first use; access it only through mulRecipe,
	// as backend workers share the Config.
	mulRecipes     map[int64]mulRecipe
	mulCombos      []linearCombo // the instructions that mulRecipes refer to
	mulRecipesOnce sync.Once

	// SIMDObjReg, if non-nil, converts a base arch register number to the
	// obj register operand needed for SIMD type t. Many SIMD architectures
	// alias registers of different widths (such as Xn/Yn/Zn on amd64, Fn/Zn
	// on arm64 SVE, or Fn/VSn on ppc64 VSX), so SSA tracks each register by
	// a single base ObjNum and relies on SIMDObjReg to select the right obj
	// register for t.
	SIMDObjReg func(reg int16, t *types.Type) int16
}

type Frontend interface {
	Logger

	// StringData returns a symbol pointing to the given string's contents.
	StringData(string) *obj.LSym

	// Given the name for a compound type, returns the name we should use
	// for the parts of that compound type.
	SplitSlot(parent *LocalSlot, suffix string, offset int64, t *types.Type) LocalSlot

	// Syslook returns a symbol of the runtime function/variable with the
	// given name.
	Syslook(string) *obj.LSym

	// UseWriteBarrier reports whether write barrier is enabled
	UseWriteBarrier() bool

	// Func returns the ir.Func of the function being compiled.
	Func() *ir.Func
}

type Logger interface {
	// Logf logs a message from the compiler.
	Logf(string, ...any)

	// Log reports whether logging is not a no-op
	// some logging calls account for more than a few heap allocations.
	Log() bool

	// Fatalf reports a compiler error and exits.
	Fatalf(pos src.XPos, msg string, args ...any)

	// Warnl writes compiler messages in the form expected by "errorcheck" tests
	Warnl(pos src.XPos, fmt_ string, args ...any)

	// Debug_checknil reports whether nil-check debugging is enabled.
	Debug_checknil() bool
}

type Types struct {
	Bool       *types.Type
	Int8       *types.Type
	Int16      *types.Type
	Int32      *types.Type
	Int64      *types.Type
	UInt8      *types.Type
	UInt16     *types.Type
	UInt32     *types.Type
	UInt64     *types.Type
	Int        *types.Type
	Float32    *types.Type
	Float64    *types.Type
	UInt       *types.Type
	Uintptr    *types.Type
	String     *types.Type
	BytePtr    *types.Type // TODO: use unsafe.Pointer instead?
	Int32Ptr   *types.Type
	UInt32Ptr  *types.Type
	IntPtr     *types.Type
	UintptrPtr *types.Type
	Float32Ptr *types.Type
	Float64Ptr *types.Type
	BytePtrPtr *types.Type
	Vec128     *types.Type
	Vec256     *types.Type
	Vec512     *types.Type
	Mask       *types.Type
}

// A mulRecipe is a way to multiply by a constant
// with a few linear combination instructions.
type mulRecipe struct {
	cost int
	form mulForm   // how the instructions are combined
	inst [3]uint16 // the instructions, as indices into Config.mulCombos
}

// A mulForm says how the instructions of a mulRecipe are combined.
type mulForm uint8

const (
	mulNone   mulForm = iota // no recipe
	mulSingle                // a single instruction applied to v and v
	mulBoth                  // the second, applied twice to the result of the first
	mulSecond                // the second, applied to v and the result of the first
	mulFirst                 // the second, applied to the result of the first and v
	mulPair                  // the third, applied to the results of the first and the second
	mulChain                 // the three in a chain, each with v as its second input
)

// A linearCombo is an instruction that computes a*x+b*y.
type linearCombo struct {
	a, b int64
	// cost, in arbitrary units (tenths of cycles, usually)
	cost int
	// builds SSA value for a*x+b*y. Use the position
	// information from m.
	build func(m, x, y *Value) *Value
}

// build returns v*x built at m, where r is the recipe for x.
func (c *Config) buildMul(r mulRecipe, m, v *Value) *Value {
	first, second, third := &c.mulCombos[r.inst[0]], &c.mulCombos[r.inst[1]], &c.mulCombos[r.inst[2]]
	switch r.form {
	case mulSingle:
		return first.build(m, v, v)
	case mulBoth:
		v = first.build(m, v, v)
		return second.build(m, v, v)
	case mulSecond:
		return second.build(m, v, first.build(m, v, v))
	case mulFirst:
		return second.build(m, first.build(m, v, v), v)
	case mulPair:
		v1 := first.build(m, v, v)
		v2 := second.build(m, v, v)
		return third.build(m, v1, v2)
	case mulChain:
		v1 := first.build(m, v, v)
		v2 := second.build(m, v1, v)
		return third.build(m, v2, v)
	}
	panic("no recipe")
}

// NewTypes creates and populates a Types.
func NewTypes() *Types {
	t := new(Types)
	t.SetTypPtrs()
	return t
}

// SetTypPtrs populates t.
func (t *Types) SetTypPtrs() {
	t.Bool = types.Types[types.TBOOL]
	t.Int8 = types.Types[types.TINT8]
	t.Int16 = types.Types[types.TINT16]
	t.Int32 = types.Types[types.TINT32]
	t.Int64 = types.Types[types.TINT64]
	t.UInt8 = types.Types[types.TUINT8]
	t.UInt16 = types.Types[types.TUINT16]
	t.UInt32 = types.Types[types.TUINT32]
	t.UInt64 = types.Types[types.TUINT64]
	t.Int = types.Types[types.TINT]
	t.Float32 = types.Types[types.TFLOAT32]
	t.Float64 = types.Types[types.TFLOAT64]
	t.UInt = types.Types[types.TUINT]
	t.Uintptr = types.Types[types.TUINTPTR]
	t.String = types.Types[types.TSTRING]
	t.BytePtr = types.NewPtr(types.Types[types.TUINT8])
	t.Int32Ptr = types.NewPtr(types.Types[types.TINT32])
	t.UInt32Ptr = types.NewPtr(types.Types[types.TUINT32])
	t.IntPtr = types.NewPtr(types.Types[types.TINT])
	t.UintptrPtr = types.NewPtr(types.Types[types.TUINTPTR])
	t.Float32Ptr = types.NewPtr(types.Types[types.TFLOAT32])
	t.Float64Ptr = types.NewPtr(types.Types[types.TFLOAT64])
	t.BytePtrPtr = types.NewPtr(types.NewPtr(types.Types[types.TUINT8]))
	t.Vec128 = types.TypeVec128
	t.Vec256 = types.TypeVec256
	t.Vec512 = types.TypeVec512
	t.Mask = types.TypeMask
}

// simdObjReg converts a base arch register number to the obj register operand
// for type t. If t is nil or not a SIMD type, or if c.SIMDObjReg is nil, reg
// is returned unchanged.
func (c *Config) simdObjReg(reg int16, t *types.Type) int16 {
	if t != nil && t.IsSIMD() && c.SIMDObjReg != nil {
		return c.SIMDObjReg(reg, t)
	}
	return reg
}

func (c *Config) HaveByteSwap(size int64) bool {
	switch size {
	case 8:
		return c.HaveBswap64
	case 4:
		return c.HaveBswap32
	case 2:
		return c.HaveBswap16
	default:
		base.Fatalf("bad size %d\n", size)
		return false
	}
}

// mulRecipe returns the recipe for multiplying by x, if there is one.
// It is safe for concurrent use.
func (c *Config) mulRecipe(x int64) (mulRecipe, bool) {
	c.mulRecipesOnce.Do(func() { c.buildRecipes(c.Arch) })
	r, ok := c.mulRecipes[x]
	return r, ok
}

func (c *Config) buildRecipes(arch string) {
	// Information for strength-reducing multiplies.
	// List all the linear combination instructions we have.
	var linearCombos []linearCombo
	r := func(a, b int64, cost int, build func(m, x, y *Value) *Value) {
		linearCombos = append(linearCombos, linearCombo{a: a, b: b, cost: cost, build: build})
	}
	var mulCost int
	switch arch {
	case "amd64":
		// Assumes that the following costs from https://gmplib.org/~tege/x86-timing.pdf:
		//    1 - addq, shlq, leaq, negq, subq
		//    3 - imulq
		// These costs limit the rewrites to two instructions.
		// Operations which have to happen in place (and thus
		// may require a reg-reg move) score slightly higher.
		mulCost = 30
		// add
		r(1, 1, 10,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue2(m.Pos, ssaop.OpAMD64ADDQ, m.Type, x, y)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64ADDL
				}
				return v
			})
		// neg
		r(-1, 0, 11,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue1(m.Pos, ssaop.OpAMD64NEGQ, m.Type, x)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64NEGL
				}
				return v
			})
		// sub
		r(1, -1, 11,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue2(m.Pos, ssaop.OpAMD64SUBQ, m.Type, x, y)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64SUBL
				}
				return v
			})
		// lea
		r(1, 2, 10,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue2(m.Pos, ssaop.OpAMD64LEAQ2, m.Type, x, y)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64LEAL2
				}
				return v
			})
		r(1, 4, 10,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue2(m.Pos, ssaop.OpAMD64LEAQ4, m.Type, x, y)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64LEAL4
				}
				return v
			})
		r(1, 8, 10,
			func(m, x, y *Value) *Value {
				v := m.Block.NewValue2(m.Pos, ssaop.OpAMD64LEAQ8, m.Type, x, y)
				if m.Type.Size() == 4 {
					v.Op = ssaop.OpAMD64LEAL8
				}
				return v
			})
		// regular shifts
		for i := 2; i < 64; i++ {
			r(1<<i, 0, 11,
				func(m, x, y *Value) *Value {
					v := m.Block.NewValue1I(m.Pos, ssaop.OpAMD64SHLQconst, m.Type, int64(i), x)
					if m.Type.Size() == 4 {
						v.Op = ssaop.OpAMD64SHLLconst
					}
					return v
				})
		}

	case "arm64":
		// Rationale (for M2 ultra):
		// - multiply is 3 cycles.
		// - add/neg/sub/shift are 1 cycle.
		// - add/neg/sub+shiftLL are 2 cycles.
		// We break ties against the multiply because using a
		// multiply also needs to load the constant into a register.
		// (It's 3 cycles and 2 instructions either way, but the
		// linear combo one might use 1 less register.)
		// The multiply constant might get lifted out of a loop though. Hmm....
		// Other arm64 chips have different tradeoffs.
		// Some chip's add+shift instructions are 1 cycle for shifts up to 4
		// and 2 cycles for shifts bigger than 4. So weight the larger shifts
		// a bit more.
		// TODO: figure out a happy medium.
		mulCost = 35
		// add
		r(1, 1, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue2(m.Pos, ssaop.OpARM64ADD, m.Type, x, y)
			})
		// neg
		r(-1, 0, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue1(m.Pos, ssaop.OpARM64NEG, m.Type, x)
			})
		// sub
		r(1, -1, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue2(m.Pos, ssaop.OpARM64SUB, m.Type, x, y)
			})
		// ADDshiftLL
		for i := 1; i < 64; i++ {
			c := 20
			if i > 4 {
				c++
			}
			r(1, 1<<i, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue2I(m.Pos, ssaop.OpARM64ADDshiftLL, m.Type, int64(i), x, y)
				})
		}
		// NEGshiftLL
		for i := 1; i < 64; i++ {
			c := 20
			if i > 4 {
				c++
			}
			r(-1<<i, 0, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue1I(m.Pos, ssaop.OpARM64NEGshiftLL, m.Type, int64(i), x)
				})
		}
		// SUBshiftLL
		for i := 1; i < 64; i++ {
			c := 20
			if i > 4 {
				c++
			}
			r(1, -1<<i, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue2I(m.Pos, ssaop.OpARM64SUBshiftLL, m.Type, int64(i), x, y)
				})
		}
		// regular shifts
		for i := 1; i < 64; i++ {
			c := 10
			if i == 1 {
				// Prefer x<<1 over x+x.
				// Note that we eventually reverse this decision in ARM64latelower.rules,
				// but this makes shift combining rules in ARM64.rules simpler.
				c--
			}
			r(1<<i, 0, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue1I(m.Pos, ssaop.OpARM64SLLconst, m.Type, int64(i), x)
				})
		}
	case "loong64":
		// - multiply is 4 cycles.
		// - add/sub/shift/alsl are 1 cycle.
		// On loong64, using a multiply also needs to load the constant into a register.
		// TODO: figure out a happy medium.
		mulCost = 45

		// add
		r(1, 1, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue2(m.Pos, ssaop.OpLOONG64ADDV, m.Type, x, y)
			})
		// neg
		r(-1, 0, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue1(m.Pos, ssaop.OpLOONG64NEGV, m.Type, x)
			})
		// sub
		r(1, -1, 10,
			func(m, x, y *Value) *Value {
				return m.Block.NewValue2(m.Pos, ssaop.OpLOONG64SUBV, m.Type, x, y)
			})

		// ADDshiftLLV
		for i := 1; i < 5; i++ {
			c := 10
			r(1, 1<<i, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue2I(m.Pos, ssaop.OpLOONG64ADDshiftLLV, m.Type, int64(i), x, y)
				})
		}

		// regular shifts
		for i := 1; i < 64; i++ {
			c := 10
			if i == 1 {
				// Prefer x<<1 over x+x.
				// Note that we eventually reverse this decision in LOONG64latelower.rules,
				// but this makes shift combining rules in LOONG64.rules simpler.
				c--
			}
			r(1<<i, 0, c,
				func(m, x, y *Value) *Value {
					return m.Block.NewValue1I(m.Pos, ssaop.OpLOONG64SLLVconst, m.Type, int64(i), x)
				})
		}
	}

	if len(linearCombos) > math.MaxUint16 {
		panic("too many linear combination instructions")
	}
	c.mulCombos = linearCombos
	c.mulRecipes = map[int64]mulRecipe{}

	// add records that x can be computed by the given combination of
	// instructions, if that is cheaper than what is known so far.
	add := func(x int64, cost int, form mulForm, first, second, third int) {
		old := c.mulRecipes[x]
		if (old.form == mulNone || cost < old.cost) && cost < mulCost {
			c.mulRecipes[x] = mulRecipe{cost: cost, form: form, inst: [3]uint16{uint16(first), uint16(second), uint16(third)}}
		}
	}

	// Single-instruction recipes.
	// The only option for the input value(s) is v.
	for i := range linearCombos {
		combo := &linearCombos[i]
		add(combo.a+combo.b, combo.cost, mulSingle, i, 0, 0)
	}
	// Two-instruction recipes.
	// A: Both of the outer's inputs are from the same single-instruction recipe.
	// B: First input is v and the second is from a single-instruction recipe.
	// C: Second input is v and the first is from a single-instruction recipe.
	// A is slightly preferred because it often needs 1 less register, so it
	// goes first.

	// A
	for i := range linearCombos {
		inner := &linearCombos[i]
		for j := range linearCombos {
			outer := &linearCombos[j]
			add((inner.a+inner.b)*(outer.a+outer.b), inner.cost+outer.cost, mulBoth, i, j, 0)
		}
	}

	// B
	for i := range linearCombos {
		inner := &linearCombos[i]
		for j := range linearCombos {
			outer := &linearCombos[j]
			add(outer.a+outer.b*(inner.a+inner.b), inner.cost+outer.cost, mulSecond, i, j, 0)
		}
	}

	// C
	for i := range linearCombos {
		inner := &linearCombos[i]
		for j := range linearCombos {
			outer := &linearCombos[j]
			add(outer.a*(inner.a+inner.b)+outer.b, inner.cost+outer.cost, mulFirst, i, j, 0)
		}
	}

	// Currently we only process 3 linear combination instructions for loong64.
	if arch == "loong64" {
		// Three-instruction recipes.
		// D: The first and the second are all single-instruction recipes, and they are also the third's inputs.
		// E: The first single-instruction is the second's input, and the second is the third's input.

		// D
		for i := range linearCombos {
			first := &linearCombos[i]
			for j := range linearCombos {
				second := &linearCombos[j]
				for k := range linearCombos {
					third := &linearCombos[k]
					x := third.a*(first.a+first.b) + third.b*(second.a+second.b)
					add(x, first.cost+second.cost+third.cost, mulPair, i, j, k)
				}
			}
		}

		// E
		for i := range linearCombos {
			first := &linearCombos[i]
			for j := range linearCombos {
				second := &linearCombos[j]
				for k := range linearCombos {
					third := &linearCombos[k]
					x := third.a*(second.a*(first.a+first.b)+second.b) + third.b
					add(x, first.cost+second.cost+third.cost, mulChain, i, j, k)
				}
			}
		}
	}

	// These cases should be handled specially by rewrite rules.
	// (Otherwise v * 1 == (neg (neg v)))
	delete(c.mulRecipes, 0)
	delete(c.mulRecipes, 1)

	// Currently:
	// len(c.mulRecipes) == 5984 on arm64
	//                       680 on amd64
	//                      9738 on loong64
	// This function takes ~2.5ms on arm64.
	//println(len(c.mulRecipes))
}
