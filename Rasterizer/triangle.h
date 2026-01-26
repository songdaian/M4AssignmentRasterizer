#pragma once

#include "mesh.h"
#include "colour.h"
#include "renderer.h"
#include "light.h"
#include "config.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <immintrin.h>

// Simple support class for a 2D vector
class vec2D {
public:
    float x, y;

    // Default constructor initializes both components to 0
    vec2D() { x = y = 0.f; };

    // Constructor initializes components with given values
    vec2D(float _x, float _y) : x(_x), y(_y) {}

    // Constructor initializes components from a vec4
    vec2D(vec4 v) {
        x = v[0];
        y = v[1];
    }

    // Display the vector components
    void display() { std::cout << x << '\t' << y << std::endl; }

    // Overloaded subtraction operator for vector subtraction
    vec2D operator- (vec2D& v) {
        vec2D q;
        q.x = x - v.x;
        q.y = y - v.y;
        return q;
    }
};

// Class representing a triangle for rendering purposes
class triangle {
    //TODO consider SoA
    Vertex v[3];       // Vertices of the triangle
    float area;        // Area of the triangle
    colour col[3];     // Colors for each vertex of the triangle
#if SIMD_DRAW
    float invArea;
#endif

public:
    // Constructor initializes the triangle with three vertices
    // Input Variables:
    // - v1, v2, v3: Vertices defining the triangle
    triangle(const Vertex& v1, const Vertex& v2, const Vertex& v3) {
#if SIMD_DRAW
        v[0] = v1; v[1] = v2; v[2] = v3;
        float e1x = v[1].p[0] - v[0].p[0];
        float e1y = v[1].p[1] - v[0].p[1];
        float e2x = v[2].p[0] - v[0].p[0];
        float e2y = v[2].p[1] - v[0].p[1];
        area = std::fabs(e1x * e2y - e1y * e2x);
        invArea = (area > 0.0001f) ? (1.0f / area) : 0.0f;
#else
        v[0] = v1;
        v[1] = v2;
        v[2] = v3;

        // Calculate the 2D area of the triangle
        vec2D e1 = vec2D(v[1].p - v[0].p);
        vec2D e2 = vec2D(v[2].p - v[0].p);
        area = std::fabs(e1.x * e2.y - e1.y * e2.x);
#endif
    }

    // Helper function to compute the cross product for barycentric coordinates
    // Input Variables:
    // - v1, v2: Edges defining the vector
    // - p: Point for which coordinates are being calculated
    float getC(vec2D v1, vec2D v2, vec2D p) {
        vec2D e = v2 - v1;
        vec2D q = p - v1;
        return q.y * e.x - q.x * e.y;
    }

    // Compute barycentric coordinates for a given point
    // Input Variables:
    // - p: Point to check within the triangle
    // Output Variables:
    // - alpha, beta, gamma: Barycentric coordinates of the point
    // Returns true if the point is inside the triangle, false otherwise
    bool getCoordinates(vec2D p, float& alpha, float& beta, float& gamma) {
        alpha = getC(vec2D(v[0].p), vec2D(v[1].p), p) / area;
        beta = getC(vec2D(v[1].p), vec2D(v[2].p), p) / area;
        gamma = getC(vec2D(v[2].p), vec2D(v[0].p), p) / area;

        if (alpha < 0.f || beta < 0.f || gamma < 0.f) return false;
        return true;
    }
#if SIMD_DRAW
    //SIMD version barycentric interpolation
#define INTERPOLATE_AVX(v0, v1, v2, alpha, beta, gamma) \
    _mm256_add_ps(_mm256_mul_ps(v0, alpha), _mm256_add_ps(_mm256_mul_ps(v1, beta), _mm256_mul_ps(v2, gamma)))
#else
    // Template function to interpolate values using barycentric coordinates
    // Input Variables:
    // - alpha, beta, gamma: Barycentric coordinates
    // - a1, a2, a3: Values to interpolate
    // Returns the interpolated value
    template <typename T>
    T interpolate(float alpha, float beta, float gamma, T a1, T a2, T a3) {
        return (a1 * alpha) + (a2 * beta) + (a3 * gamma);
    }
#endif
    // Draw the triangle on the canvas
    // Input Variables:
    // - renderer: Renderer object for drawing
    // - L: Light object for shading calculations
    // - ka, kd: Ambient and diffuse lighting coefficients
    void draw(Renderer& renderer, Light& L, float ka, float kd) {
#if SIMD_DRAW
        if (area < 1.f) return;

        vec2D minV, maxV;
        getBoundsWindow(renderer.canvas, minV, maxV);
        int minX = (int)minV.x;
        int maxX = (int)ceil(maxV.x);
        int minY = (int)minV.y;
        int maxY = (int)ceil(maxV.y);

        // Edge Function( (y1-y2)x + (x2-x1)y + x1(y2-y1)-y1(x2-x1) ) 
        // result = 2*triangle area (signed)    
        // Edge 01: v0 -> v1
        float a0 = v[0].p[1] - v[1].p[1];
        float b0 = v[1].p[0] - v[0].p[0];
        float c0 = -a0 * v[0].p[0] - b0 * v[0].p[1];
        // Edge 12: v1 -> v2
        float a1 = v[1].p[1] - v[2].p[1];
        float b1 = v[2].p[0] - v[1].p[0];
        float c1 = -a1 * v[1].p[0] - b1 * v[1].p[1];
        // Edge 20: v2 -> v0
        float a2 = v[2].p[1] - v[0].p[1];
        float b2 = v[0].p[0] - v[2].p[0];
        float c2 = -a2 * v[2].p[0] - b2 * v[2].p[1];

        //edge function coefficients 8float
        __m256 va0 = _mm256_set1_ps(a0); 
        __m256 vb0 = _mm256_set1_ps(b0); 
        __m256 vc0 = _mm256_set1_ps(c0);
        __m256 va1 = _mm256_set1_ps(a1); 
        __m256 vb1 = _mm256_set1_ps(b1); 
        __m256 vc1 = _mm256_set1_ps(c1);
        __m256 va2 = _mm256_set1_ps(a2); 
        __m256 vb2 = _mm256_set1_ps(b2); 
        __m256 vc2 = _mm256_set1_ps(c2);

        //Constants
        __m256 vInvArea = _mm256_set1_ps(invArea);
        __m256 vZero = _mm256_setzero_ps();
        __m256 vStepX = _mm256_setr_ps(0, 1, 2, 3, 4, 5, 6, 7);
        __m256 v255 = _mm256_set1_ps(255.0f);


        __m256 v0_rgb_r = _mm256_set1_ps(v[0].rgb.r);
        __m256 v0_rgb_g = _mm256_set1_ps(v[0].rgb.g);
        __m256 v0_rgb_b = _mm256_set1_ps(v[0].rgb.b);
        __m256 v1_rgb_r = _mm256_set1_ps(v[1].rgb.r);
        __m256 v1_rgb_g = _mm256_set1_ps(v[1].rgb.g);
        __m256 v1_rgb_b = _mm256_set1_ps(v[1].rgb.b);
        __m256 v2_rgb_r = _mm256_set1_ps(v[2].rgb.r);
        __m256 v2_rgb_g = _mm256_set1_ps(v[2].rgb.g);
        __m256 v2_rgb_b = _mm256_set1_ps(v[2].rgb.b);

        __m256 v0_n_x = _mm256_set1_ps(v[0].normal.x);
        __m256 v0_n_y = _mm256_set1_ps(v[0].normal.y);
        __m256 v0_n_z = _mm256_set1_ps(v[0].normal.z);
        __m256 v1_n_x = _mm256_set1_ps(v[1].normal.x);
        __m256 v1_n_y = _mm256_set1_ps(v[1].normal.y);
        __m256 v1_n_z = _mm256_set1_ps(v[1].normal.z);
        __m256 v2_n_x = _mm256_set1_ps(v[2].normal.x);
        __m256 v2_n_y = _mm256_set1_ps(v[2].normal.y);
        __m256 v2_n_z = _mm256_set1_ps(v[2].normal.z);

        __m256 v0_z = _mm256_set1_ps(v[0].p[2]);
        __m256 v1_z = _mm256_set1_ps(v[1].p[2]);
        __m256 v2_z = _mm256_set1_ps(v[2].p[2]);

        L.omega_i.normalise();
        auto KdLL = L.L * kd;
        auto ambient = L.ambient * ka;
        __m256 vL_x = _mm256_set1_ps(L.omega_i.x);
        __m256 vL_y = _mm256_set1_ps(L.omega_i.y);
        __m256 vL_z = _mm256_set1_ps(L.omega_i.z);
        __m256 vKdLLR = _mm256_set1_ps(KdLL.r);
        __m256 vKdLLG = _mm256_set1_ps(KdLL.g);
        __m256 vKdLLB = _mm256_set1_ps(KdLL.b);    
        __m256 vAmbR = _mm256_set1_ps(ambient.r);
        __m256 vAmbG = _mm256_set1_ps(ambient.g);
        __m256 vAmbB = _mm256_set1_ps(ambient.b);

        for (int y = minY; y < maxY; y++) {
            float fy = (float)y;
            __m256 vY = _mm256_set1_ps(fy);

            unsigned char* imgRowPtr = &renderer.canvas.backBuffer()[((y * renderer.canvas.width) + 0) * 3];
            for (int x = minX; x < maxX; x += 8) {
                __m256 vX = _mm256_add_ps(_mm256_set1_ps((float)x), vStepX);
                __m256 e0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(va0, vX), _mm256_mul_ps(vb0, vY)), vc0);
                __m256 e1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(va1, vX), _mm256_mul_ps(vb1, vY)), vc1);
                __m256 e2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(va2, vX), _mm256_mul_ps(vb2, vY)), vc2);
                // e1>=0 && (e2>=0 && e3>=0)
                __m256 mask = _mm256_and_ps(_mm256_cmp_ps(e0, vZero, _CMP_GE_OQ),
                    _mm256_and_ps(_mm256_cmp_ps(e1, vZero, _CMP_GE_OQ), _mm256_cmp_ps(e2, vZero, _CMP_GE_OQ))
                );
                //skip if all 8 pixels are not in triangle
                int maskInt = _mm256_movemask_ps(mask);
                if (maskInt == 0) continue; 

                __m256 vAlpha = _mm256_mul_ps(e0, vInvArea);
                __m256 vBeta = _mm256_mul_ps(e1, vInvArea);
                __m256 vGamma = _mm256_mul_ps(e2, vInvArea);

                //depth test
                __m256 vCurrentZ = INTERPOLATE_AVX(v0_z, v1_z, v2_z, vAlpha, vBeta, vGamma);
                float* zPtr = &renderer.zbuffer(x, y);
                __m256 vZBuffer = _mm256_loadu_ps(zPtr);
                // 0.001f < curZ < bufferZ
                __m256 zTestMask = _mm256_and_ps(
                    _mm256_cmp_ps(vZBuffer, vCurrentZ, _CMP_GT_OQ),
                    _mm256_cmp_ps(vCurrentZ, _mm256_set1_ps(0.001f), _CMP_GT_OQ)
                );
                // ( edge test + depth test)
                __m256 finalMask = _mm256_and_ps(mask, zTestMask);
                int finalMaskInt = _mm256_movemask_ps(finalMask);
                if (finalMaskInt == 0) continue;

                // interpolate and normalise normal
                __m256 nx = INTERPOLATE_AVX(v0_n_x, v1_n_x, v2_n_x, vAlpha, vBeta, vGamma);
                __m256 ny = INTERPOLATE_AVX(v0_n_y, v1_n_y, v2_n_y, vAlpha, vBeta, vGamma);
                __m256 nz = INTERPOLATE_AVX(v0_n_z, v1_n_z, v2_n_z, vAlpha, vBeta, vGamma);
                // using rsqrt(x^2 + y^2 + z^2) to calculate invLen
                __m256 dotNN = _mm256_add_ps(_mm256_mul_ps(nx, nx), _mm256_add_ps(_mm256_mul_ps(ny, ny), _mm256_mul_ps(nz, nz)));
                __m256 invLen = _mm256_rsqrt_ps(dotNN);
                nx = _mm256_mul_ps(nx, invLen);
                ny = _mm256_mul_ps(ny, invLen);
                nz = _mm256_mul_ps(nz, invLen);

                __m256 r = INTERPOLATE_AVX(v0_rgb_r, v1_rgb_r, v2_rgb_r, vAlpha, vBeta, vGamma);
                __m256 g = INTERPOLATE_AVX(v0_rgb_g, v1_rgb_g, v2_rgb_g, vAlpha, vBeta, vGamma);
                __m256 b = INTERPOLATE_AVX(v0_rgb_b, v1_rgb_b, v2_rgb_b, vAlpha, vBeta, vGamma);

                // Dot Product = max((nx * vL_x + ny *vL_y + nz * vL_z) , 0)
                __m256 dotNL = _mm256_max_ps(_mm256_add_ps(_mm256_mul_ps(nx, vL_x),
                    _mm256_add_ps(_mm256_mul_ps(ny, vL_y), _mm256_mul_ps(nz, vL_z))), vZero);

                // Shading: (Color * dotNL) * (LightColor * Kd) + (Ambient * ka)
                r = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(r, dotNL), vKdLLR), vAmbR);
                g = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(g, dotNL), vKdLLG), vAmbG);
                b = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(b, dotNL), vKdLLB), vAmbB);
                // to RGB
                __m256i iR = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(r, v255)));
                __m256i iG = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(g, v255)));
                __m256i iB = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_mul_ps(b, v255)));

                // write to zBuffer
                _mm256_maskstore_ps(zPtr, _mm256_castps_si256(finalMask), vCurrentZ);
                // write to canvas
                int fMask = _mm256_movemask_ps(finalMask);
UNROLL(4)
                for (int i = 0; i < 8; ++i) {
                    if ((fMask >> i) & 1) {
                        int offset = (x + i) * 3;
                        imgRowPtr[offset] = (unsigned char)((int*)&iR)[i];
                        imgRowPtr[offset + 1] = (unsigned char)((int*)&iG)[i];
                        imgRowPtr[offset + 2] = (unsigned char)((int*)&iB)[i];
                    }
                }
                
            }
        }
#else
        vec2D minV, maxV;

        // Get the screen-space bounds of the triangle
        getBoundsWindow(renderer.canvas, minV, maxV);

        // Skip very small triangles
        if (area < 1.f) return;

        // Iterate over the bounding box and check each pixel
        for (int y = (int)(minV.y); y < (int)ceil(maxV.y); y++) {
            for (int x = (int)(minV.x); x < (int)ceil(maxV.x); x++) {
                float alpha, beta, gamma;

                // Check if the pixel lies inside the triangle
                if (getCoordinates(vec2D((float)x, (float)y), alpha, beta, gamma)) {
                    // Interpolate color, depth, and normals
                    colour c = interpolate(beta, gamma, alpha, v[0].rgb, v[1].rgb, v[2].rgb);
                    c.clampColour();
                    float depth = interpolate(beta, gamma, alpha, v[0].p[2], v[1].p[2], v[2].p[2]);
                    vec4 normal = interpolate(beta, gamma, alpha, v[0].normal, v[1].normal, v[2].normal);
                    normal.normalise();

                    // Perform Z-buffer test and apply shading
                    if (renderer.zbuffer(x, y) > depth && depth > 0.001f) {
                        // typical shader begin
                        L.omega_i.normalise();
                        float dot = std::max(vec4::dot(L.omega_i, normal), 0.0f);
                        colour a = (c * kd) * (L.L * dot) + (L.ambient * ka); // using kd instead of ka for ambient
                        // typical shader end
                        unsigned char r, g, b;
                        a.toRGB(r, g, b);
                        renderer.canvas.draw(x, y, r, g, b);
                        renderer.zbuffer(x, y) = depth;
                    }
                }
            }
        }
#endif
    }

    // Compute the 2D bounds of the triangle
    // Output Variables:
    // - minV, maxV: Minimum and maximum bounds in 2D space
    void getBounds(vec2D& minV, vec2D& maxV) {
        minV = vec2D(v[0].p);
        maxV = vec2D(v[0].p);
        for (unsigned int i = 1; i < 3; i++) {
            minV.x = std::min(minV.x, v[i].p[0]);
            minV.y = std::min(minV.y, v[i].p[1]);
            maxV.x = std::max(maxV.x, v[i].p[0]);
            maxV.y = std::max(maxV.y, v[i].p[1]);
        }
    }

    // Compute the 2D bounds of the triangle, clipped to the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    // Output Variables:
    // - minV, maxV: Clipped minimum and maximum bounds
    void getBoundsWindow(GamesEngineeringBase::Window& canvas, vec2D& minV, vec2D& maxV) {
        getBounds(minV, maxV);
        minV.x = std::max(minV.x, static_cast<float>(0));
        minV.y = std::max(minV.y, static_cast<float>(0));
        maxV.x = std::min(maxV.x, static_cast<float>(canvas.getWidth()));
        maxV.y = std::min(maxV.y, static_cast<float>(canvas.getHeight()));
    }

    // Debugging utility to display the triangle bounds on the canvas
    // Input Variables:
    // - canvas: Reference to the rendering canvas
    void drawBounds(GamesEngineeringBase::Window& canvas) {
        vec2D minV, maxV;
        getBounds(minV, maxV);

        for (int y = (int)minV.y; y < (int)maxV.y; y++) {
            for (int x = (int)minV.x; x < (int)maxV.x; x++) {
                canvas.draw(x, y, 255, 0, 0);
            }
        }
    }

    // Debugging utility to display the coordinates of the triangle vertices
    void display() {
        for (unsigned int i = 0; i < 3; i++) {
            v[i].p.display();
        }
        std::cout << std::endl;
    }
};
