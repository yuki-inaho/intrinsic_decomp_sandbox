//go:build amd64

#include "textflag.h"

// Specialised radix-2 / radix-4 butterflies (see radix.go for the formulas).
// radix_avx2_amd64.s and radix_avx512_amd64.s are the same code for 8 (YMM) and 16 (ZMM)
// lanes; edit both together. Register use: Z0-Z8 data, Z9 = s, Z10-Z15 twiddles.

// func radix2AVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)
TEXT ·radix2AVX512(SB), NOSPLIT, $0-72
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
	MOVQ coef+64(FP), BX
	VBROADCASTSS 0(BX), Z10
	VBROADCASTSS 4(BX), Z11
	XORQ AX, AX

r2loop:
	LEAQ (R9)(AX*1), DX
	VMOVUPS (DX), Z0
	VMOVUPS (DX)(R10*1), Z1
	ADDQ R11, DX
	VMOVUPS (DX), Z2
	VMOVUPS (DX)(R10*1), Z3
	VADDPS Z2, Z0, Z4
	VADDPS Z3, Z1, Z5
	VSUBPS Z2, Z0, Z0        // d = x0 - x1
	VSUBPS Z3, Z1, Z1
	LEAQ (DI)(AX*1), DX
	VMOVUPS Z4, (DX)
	VMOVUPS Z5, (DX)(SI*1)
	VMULPS Z10, Z0, Z4       // y1 = d * w
	VFNMADD231PS Z11, Z1, Z4
	VMULPS Z11, Z0, Z5
	VFMADD231PS Z10, Z1, Z5
	ADDQ R8, DX
	VMOVUPS Z4, (DX)
	VMOVUPS Z5, (DX)(SI*1)
	ADDQ $64, AX
	CMPQ AX, CX
	JLT r2loop
	VZEROUPPER
	RET

// func radix4AVX512(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)
TEXT ·radix4AVX512(SB), NOSPLIT, $0-72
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
	MOVQ coef+64(FP), BX
	VBROADCASTSS 0(BX), Z10
	VBROADCASTSS 4(BX), Z11
	VBROADCASTSS 8(BX), Z12
	VBROADCASTSS 12(BX), Z13
	VBROADCASTSS 16(BX), Z14
	VBROADCASTSS 20(BX), Z15
	VBROADCASTSS 24(BX), Z9
	XORQ AX, AX

r4loop:
	LEAQ (R9)(AX*1), DX      // x0
	VMOVUPS (DX), Z0
	VMOVUPS (DX)(R10*1), Z1
	ADDQ R11, DX             // x1
	VMOVUPS (DX), Z2
	VMOVUPS (DX)(R10*1), Z3
	ADDQ R11, DX             // x2
	VMOVUPS (DX), Z4
	VMOVUPS (DX)(R10*1), Z5
	ADDQ R11, DX             // x3
	VMOVUPS (DX), Z6
	VMOVUPS (DX)(R10*1), Z7
	VSUBPS Z4, Z0, Z8        // t1r
	VADDPS Z4, Z0, Z0        // t0r
	VSUBPS Z5, Z1, Z4        // t1i
	VADDPS Z5, Z1, Z1        // t0i
	VADDPS Z6, Z2, Z5        // t2r
	VSUBPS Z6, Z2, Z2        // dr = x1r - x3r
	VADDPS Z7, Z3, Z6        // t2i
	VSUBPS Z7, Z3, Z3        // di = x1i - x3i
	VMULPS Z9, Z3, Z7        // s*di   (t3r = -s*di)
	VMULPS Z9, Z2, Z3        // t3i = s*dr
	LEAQ (DI)(AX*1), DX      // y0 = t0 + t2
	VADDPS Z5, Z0, Z2
	VMOVUPS Z2, (DX)
	VADDPS Z6, Z1, Z2
	VMOVUPS Z2, (DX)(SI*1)
	VSUBPS Z5, Z0, Z0        // a = t0 - t2
	VSUBPS Z6, Z1, Z1
	VMULPS Z12, Z0, Z5       // y2 = a * w2
	VFNMADD231PS Z13, Z1, Z5
	VMULPS Z13, Z0, Z6
	VFMADD231PS Z12, Z1, Z6
	LEAQ (DX)(R8*2), BX
	VMOVUPS Z5, (BX)
	VMOVUPS Z6, (BX)(SI*1)
	VSUBPS Z7, Z8, Z0        // a = t1 + t3
	VADDPS Z3, Z4, Z1
	VMULPS Z10, Z0, Z5       // y1 = a * w1
	VFNMADD231PS Z11, Z1, Z5
	VMULPS Z11, Z0, Z6
	VFMADD231PS Z10, Z1, Z6
	ADDQ R8, DX
	VMOVUPS Z5, (DX)
	VMOVUPS Z6, (DX)(SI*1)
	VADDPS Z7, Z8, Z0        // a = t1 - t3
	VSUBPS Z3, Z4, Z1
	VMULPS Z14, Z0, Z5       // y3 = a * w3
	VFNMADD231PS Z15, Z1, Z5
	VMULPS Z15, Z0, Z6
	VFMADD231PS Z14, Z1, Z6
	ADDQ R8, BX
	VMOVUPS Z5, (BX)
	VMOVUPS Z6, (BX)(SI*1)
	ADDQ $64, AX
	CMPQ AX, CX
	JLT r4loop
	VZEROUPPER
	RET
