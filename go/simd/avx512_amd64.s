//go:build amd64

#include "textflag.h"

// avx2_amd64.s and avx512_amd64.s are the same routine for 8 (YMM) and 16 (ZMM) lanes; edit both together.

// func butterflyAVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)
// n is a positive multiple of 16. For each block of 16 lanes and each output t,
// acc = sum_k coef[t][k] * x_k is formed in registers and stored to y_t.
// Imaginary planes are addressed as real pointer + (imag base - real base).
TEXT ·butterflyAVX512(SB), NOSPLIT, $0-72
	MOVQ yr+0(FP), DI
	MOVQ yi+8(FP), SI
	SUBQ DI, SI              // SI = yi - yr (bytes)
	MOVQ ys+16(FP), R8
	SHLQ $2, R8              // ys in bytes
	MOVQ xr+24(FP), R9
	MOVQ xi+32(FP), R10
	SUBQ R9, R10             // R10 = xi - xr (bytes)
	MOVQ xs+40(FP), R11
	SHLQ $2, R11             // xs in bytes
	MOVQ n+48(FP), CX
	SHLQ $2, CX              // end offset in bytes
	MOVQ r+56(FP), DX
	XORQ AX, AX              // byte offset of the current lane block

block:
	MOVQ coef+64(FP), BX     // coefficient pointer, advances 8 bytes per (t,k)
	LEAQ (DI)(AX*1), R12     // y_t real pointer for this block
	MOVQ DX, R14             // t counter

tloop:
	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	LEAQ (R9)(AX*1), R13     // x_k real pointer
	MOVQ DX, R15             // k counter

kloop:
	VMOVUPS (R13), Z2
	VMOVUPS (R13)(R10*1), Z3
	VBROADCASTSS 0(BX), Z4
	VBROADCASTSS 4(BX), Z5
	VFMADD231PS Z4, Z2, Z0   // accr += cr*xr
	VFNMADD231PS Z5, Z3, Z0  // accr -= ci*xi
	VFMADD231PS Z4, Z3, Z1   // acci += cr*xi
	VFMADD231PS Z5, Z2, Z1   // acci += ci*xr
	ADDQ $8, BX
	ADDQ R11, R13
	DECQ R15
	JNZ kloop

	VMOVUPS Z0, (R12)
	VMOVUPS Z1, (R12)(SI*1)
	ADDQ R8, R12
	DECQ R14
	JNZ tloop

	ADDQ $64, AX
	CMPQ AX, CX
	JLT block
	VZEROUPPER
	RET
