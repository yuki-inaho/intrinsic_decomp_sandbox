//go:build amd64

#include "textflag.h"

// Specialised radix-2 / radix-4 butterflies (see radix.go for the formulas).
// radix_avx2_amd64.s and radix_avx512_amd64.s are the same code for 8 (YMM) and 16 (ZMM)
// lanes; edit both together. Register use: Y0-Y8 data, Y9 = s, Y10-Y15 twiddles.

// func radix2AVX2(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)
TEXT ·radix2AVX2(SB), NOSPLIT, $0-72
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
	VBROADCASTSS 0(BX), Y10
	VBROADCASTSS 4(BX), Y11
	XORQ AX, AX

r2loop:
	LEAQ (R9)(AX*1), DX
	VMOVUPS (DX), Y0
	VMOVUPS (DX)(R10*1), Y1
	ADDQ R11, DX
	VMOVUPS (DX), Y2
	VMOVUPS (DX)(R10*1), Y3
	VADDPS Y2, Y0, Y4
	VADDPS Y3, Y1, Y5
	VSUBPS Y2, Y0, Y0        // d = x0 - x1
	VSUBPS Y3, Y1, Y1
	LEAQ (DI)(AX*1), DX
	VMOVUPS Y4, (DX)
	VMOVUPS Y5, (DX)(SI*1)
	VMULPS Y10, Y0, Y4       // y1 = d * w
	VFNMADD231PS Y11, Y1, Y4
	VMULPS Y11, Y0, Y5
	VFMADD231PS Y10, Y1, Y5
	ADDQ R8, DX
	VMOVUPS Y4, (DX)
	VMOVUPS Y5, (DX)(SI*1)
	ADDQ $32, AX
	CMPQ AX, CX
	JLT r2loop
	VZEROUPPER
	RET

// func radix4AVX2(yr, yi *float32, ys int, xr, xi *float32, xs int, n, r int, coef *float32)
TEXT ·radix4AVX2(SB), NOSPLIT, $0-72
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
	VBROADCASTSS 0(BX), Y10
	VBROADCASTSS 4(BX), Y11
	VBROADCASTSS 8(BX), Y12
	VBROADCASTSS 12(BX), Y13
	VBROADCASTSS 16(BX), Y14
	VBROADCASTSS 20(BX), Y15
	VBROADCASTSS 24(BX), Y9
	XORQ AX, AX

r4loop:
	LEAQ (R9)(AX*1), DX      // x0
	VMOVUPS (DX), Y0
	VMOVUPS (DX)(R10*1), Y1
	ADDQ R11, DX             // x1
	VMOVUPS (DX), Y2
	VMOVUPS (DX)(R10*1), Y3
	ADDQ R11, DX             // x2
	VMOVUPS (DX), Y4
	VMOVUPS (DX)(R10*1), Y5
	ADDQ R11, DX             // x3
	VMOVUPS (DX), Y6
	VMOVUPS (DX)(R10*1), Y7
	VSUBPS Y4, Y0, Y8        // t1r
	VADDPS Y4, Y0, Y0        // t0r
	VSUBPS Y5, Y1, Y4        // t1i
	VADDPS Y5, Y1, Y1        // t0i
	VADDPS Y6, Y2, Y5        // t2r
	VSUBPS Y6, Y2, Y2        // dr = x1r - x3r
	VADDPS Y7, Y3, Y6        // t2i
	VSUBPS Y7, Y3, Y3        // di = x1i - x3i
	VMULPS Y9, Y3, Y7        // s*di   (t3r = -s*di)
	VMULPS Y9, Y2, Y3        // t3i = s*dr
	LEAQ (DI)(AX*1), DX      // y0 = t0 + t2
	VADDPS Y5, Y0, Y2
	VMOVUPS Y2, (DX)
	VADDPS Y6, Y1, Y2
	VMOVUPS Y2, (DX)(SI*1)
	VSUBPS Y5, Y0, Y0        // a = t0 - t2
	VSUBPS Y6, Y1, Y1
	VMULPS Y12, Y0, Y5       // y2 = a * w2
	VFNMADD231PS Y13, Y1, Y5
	VMULPS Y13, Y0, Y6
	VFMADD231PS Y12, Y1, Y6
	LEAQ (DX)(R8*2), BX
	VMOVUPS Y5, (BX)
	VMOVUPS Y6, (BX)(SI*1)
	VSUBPS Y7, Y8, Y0        // a = t1 + t3
	VADDPS Y3, Y4, Y1
	VMULPS Y10, Y0, Y5       // y1 = a * w1
	VFNMADD231PS Y11, Y1, Y5
	VMULPS Y11, Y0, Y6
	VFMADD231PS Y10, Y1, Y6
	ADDQ R8, DX
	VMOVUPS Y5, (DX)
	VMOVUPS Y6, (DX)(SI*1)
	VADDPS Y7, Y8, Y0        // a = t1 - t3
	VSUBPS Y3, Y4, Y1
	VMULPS Y14, Y0, Y5       // y3 = a * w3
	VFNMADD231PS Y15, Y1, Y5
	VMULPS Y15, Y0, Y6
	VFMADD231PS Y14, Y1, Y6
	ADDQ R8, BX
	VMOVUPS Y5, (BX)
	VMOVUPS Y6, (BX)(SI*1)
	ADDQ $32, AX
	CMPQ AX, CX
	JLT r4loop
	VZEROUPPER
	RET
