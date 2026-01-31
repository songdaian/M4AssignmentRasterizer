#include <iostream>
#define _USE_MATH_DEFINES
#include <cmath>

#include "GamesEngineeringBase.h" // Include the GamesEngineeringBase header
#include <algorithm>
#include <chrono>

#include <cmath>
#include "matrix.h"
#include "colour.h"
#include "mesh.h"
#include "zbuffer.h"
#include "renderer.h"
#include "RNG.h"
#include "light.h"
#include "triangle.h"
#include "config.h"
#include "ThreadPool.h"


#if MULTITHREADS
struct ProjectedTriangle {
    Vertex t[3];
    int minX, minY, maxX, maxY;
    float ka, kd;
};

struct RenderContext {
    ThreadPool pool;
    std::vector<std::vector<int>> tileBuckets;//every tile has a vector of indexes of triangles
    std::vector<ProjectedTriangle> projTris;
    int tilesX, tilesY;
    //const int tileSize = 128; now in config.h

    RenderContext(int numThreads, int w, int h)
        : pool(numThreads) {
        tilesX = (tileSize + w - 1) / tileSize;
        tilesY = (tileSize + h - 1) / tileSize;
        tileBuckets.resize(tilesX * tilesY);
        projTris.reserve(1000);
    }

    void clear() {
        for (auto& bucket : tileBuckets) bucket.clear();
        projTris.clear();
    }
};

//For every object in the scene, push triangles to tile buckets
//Since binning is based on screen cordinates, projection should be done here.
void preprocessMesh(Renderer& renderer, Mesh* mesh, const matrix& camera, RenderContext& ctx) {
    matrix p = renderer.perspective * camera * mesh->world;
    int canvasW = renderer.canvas.getWidth();
    int canvasH = renderer.canvas.getHeight();

    for (auto& ind : mesh->triangles) {
        ProjectedTriangle pt;
        bool clip = false;

        for (int i = 0; i < 3; i++) {
            pt.t[i].p = p * mesh->vertices[ind.v[i]].p;
            pt.t[i].p.divideW();
            if (fabs(pt.t[i].p[2]) > 1.0f) { clip = true; break; }// z-axis clipping

            pt.t[i].normal = mesh->world * mesh->vertices[ind.v[i]].normal;
            pt.t[i].normal.normalise();
            pt.t[i].rgb = mesh->vertices[ind.v[i]].rgb;
            //viewport transform
            pt.t[i].p[0] = (pt.t[i].p[0] + 1.f) * 0.5f * canvasW;
            pt.t[i].p[1] = (1.0f - (pt.t[i].p[1] + 1.f) * 0.5f) * canvasH; 
        }

        if (clip) continue;
        //AABB
        pt.minX = std::max(0, (int)std::floor(std::min({ pt.t[0].p[0], pt.t[1].p[0], pt.t[2].p[0] })));
        pt.maxX = std::min(canvasW - 1, (int)std::ceil(std::max({ pt.t[0].p[0], pt.t[1].p[0], pt.t[2].p[0] })));
        pt.minY = std::max(0, (int)std::floor(std::min({ pt.t[0].p[1], pt.t[1].p[1], pt.t[2].p[1] })));
        pt.maxY = std::min(canvasH - 1, (int)std::ceil(std::max({ pt.t[0].p[1], pt.t[1].p[1], pt.t[2].p[1] })));

        if (pt.minX > pt.maxX || pt.minY > pt.maxY) continue;
        pt.ka = mesh->ka;
        pt.kd = mesh->kd;

        //push screen space triangles into vector
        int triIdx = (int)ctx.projTris.size();
        ctx.projTris.push_back(pt);

        //push triangle index into buckets
        int startTX = pt.minX / tileSize;
        int endTX = pt.maxX / tileSize;
        int startTY = pt.minY / tileSize;
        int endTY = pt.maxY / tileSize;
        for (int ty = startTY; ty <= endTY; ++ty) {
            for (int tx = startTX; tx <= endTX; ++tx) {
                ctx.tileBuckets[ty * ctx.tilesX + tx].push_back(triIdx);
            }
        }
    }
}

//push all tasks to queue
void renderTiles(Renderer& renderer, Light& L, RenderContext& ctx) {
    int totalTiles = ctx.tilesX * ctx.tilesY;
    std::atomic<int> completedTiles{ 0 };

    for (int i = 0; i < totalTiles; ++i) {
        if (ctx.tileBuckets[i].empty()) {
            completedTiles++;
            continue;
        }

        ctx.pool.enqueue([&renderer, &L, &ctx, i, &completedTiles]() {
            // tile boundaries
            int tx = (i % ctx.tilesX) * tileSize;
            int ty = (i / ctx.tilesX) * tileSize;

            for (int triIdx : ctx.tileBuckets[i]) {
                auto& pt = ctx.projTris[triIdx];
                triangle tri(pt.t[0], pt.t[1], pt.t[2]);
                tri.draw(renderer, L, pt.ka, pt.kd, tx, ty, tileSize, tileSize);
            }
            completedTiles++;
            });
    }
    while (completedTiles < totalTiles) {
        std::this_thread::yield();
    }
}
#else
// Main rendering function that processes a mesh, transforms its vertices, applies lighting, and draws triangles on the canvas.
// Input Variables:
// - renderer: The Renderer object used for drawing.
// - mesh: Pointer to the Mesh object containing vertices and triangles to render.
// - camera: Matrix representing the camera's transformation.
// - L: Light object representing the lighting parameters.
void render(Renderer& renderer, Mesh* mesh, matrix& camera, Light& L) {
    // Combine perspective, camera, and world transformations for the mesh
    matrix p = renderer.perspective * camera * mesh->world;

    // Iterate through all triangles in the mesh
    for (triIndices& ind : mesh->triangles) {
        Vertex t[3]; // Temporary array to store transformed triangle vertices

        // Transform each vertex of the triangle
        UNROLL(3)
            for (unsigned int i = 0; i < 3; i++) {
                t[i].p = p * mesh->vertices[ind.v[i]].p; // Apply transformations
                t[i].p.divideW(); // Perspective division to normalize coordinates

                // Transform normals into world space for accurate lighting
                // no need for perspective correction as no shearing or non-uniform scaling
                t[i].normal = mesh->world * mesh->vertices[ind.v[i]].normal;
                t[i].normal.normalise();

                // Map normalized device coordinates to screen space
                t[i].p[0] = (t[i].p[0] + 1.f) * 0.5f * static_cast<float>(renderer.canvas.getWidth());
                t[i].p[1] = (t[i].p[1] + 1.f) * 0.5f * static_cast<float>(renderer.canvas.getHeight());
                t[i].p[1] = renderer.canvas.getHeight() - t[i].p[1]; // Invert y-axis

                // Copy vertex colours
                t[i].rgb = mesh->vertices[ind.v[i]].rgb;
            }

        // Clip triangles with Z-values outside [-1, 1]
        if (fabs(t[0].p[2]) > 1.0f || fabs(t[1].p[2]) > 1.0f || fabs(t[2].p[2]) > 1.0f) continue;

        // Create a triangle object and render it
        triangle tri(t[0], t[1], t[2]);
        tri.draw(renderer, L, mesh->ka, mesh->kd);
    }
}
#endif

// Utility function to generate a random rotation matrix
// No input variables
matrix makeRandomRotation() {
    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();
    unsigned int r = rng.getRandomInt(0, 3);

    switch (r) {
    case 0: return matrix::makeRotateX(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 1: return matrix::makeRotateY(rng.getRandomFloat(0.f, 2.0f * M_PI));
    case 2: return matrix::makeRotateZ(rng.getRandomFloat(0.f, 2.0f * M_PI));
    default: return matrix::makeIdentity();
    }
}


// Function to render a scene with multiple objects and dynamic transformations
// No input variables
void scene1() {
    Renderer renderer;
    matrix camera;
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

    bool running = true;

    std::vector<Mesh*> scene;
#if MULTITHREADS
    int screenW = renderer.canvas.getWidth();
    int screenH = renderer.canvas.getHeight();
    RenderContext ctx(numThreads, screenW, screenH);
#endif
    // Create a scene of 40 cubes with random rotations
    for (unsigned int i = 0; i < 20; i++) {
        Mesh* m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(-2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
        m = new Mesh();
        *m = Mesh::makeCube(1.f);
        m->world = matrix::makeTranslation(2.0f, 0.0f, (-3 * static_cast<float>(i))) * makeRandomRotation();
        scene.push_back(m);
    }

    float zoffset = 8.0f; // Initial camera Z-offset
    float step = -0.1f;  // Step size for camera movement

    auto start = std::chrono::high_resolution_clock::now();
    std::chrono::time_point<std::chrono::high_resolution_clock> end;
    int cycle = 0;

    // Main rendering loop
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();
#if MULTITHREADS
        ctx.clear();
#endif
        camera = matrix::makeTranslation(0, 0, -zoffset); // Update camera position

        // Rotate the first two cubes in the scene
        scene[0]->world = scene[0]->world * matrix::makeRotateXYZ(0.1f, 0.1f, 0.0f);
        scene[1]->world = scene[1]->world * matrix::makeRotateXYZ(0.0f, 0.1f, 0.2f);

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;

        zoffset += step;
        if (zoffset < -60.f || zoffset > 8.f) {
            step *= -1.f;
            if (++cycle % 2 == 0) {
                end = std::chrono::high_resolution_clock::now();
                std::cout << cycle / 2 << " :" << std::chrono::duration<double, std::milli>(end - start).count() << "ms\n";
                start = std::chrono::high_resolution_clock::now();
            }
        }
#if MULTITHREADS
        for (auto& m : scene) {
            preprocessMesh(renderer, m, camera, ctx);
        }
        renderTiles(renderer, L, ctx);
#else
        for (auto& m : scene)
            render(renderer, m, camera, L);
#endif
        renderer.present();
    }

    for (auto& m : scene)
        delete m;
}

// Scene with a grid of cubes and a moving sphere
// No input variables
void scene2() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };
#if MULTITHREADS
    int screenW = renderer.canvas.getWidth();
    int screenH = renderer.canvas.getHeight();
    RenderContext ctx(numThreads, screenW, screenH);
#endif
    std::vector<Mesh*> scene;

    struct rRot { float x; float y; float z; }; // Structure to store random rotation parameters
    std::vector<rRot> rotations;

    RandomNumberGenerator& rng = RandomNumberGenerator::getInstance();

    // Create a grid of cubes with random rotations
    for (unsigned int y = 0; y < 6; y++) {
        for (unsigned int x = 0; x < 8; x++) {
            Mesh* m = new Mesh();
            *m = Mesh::makeCube(1.f);
            scene.push_back(m);
            m->world = matrix::makeTranslation(-7.0f + (static_cast<float>(x) * 2.f), 5.0f - (static_cast<float>(y) * 2.f), -8.f);
            rRot r{ rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f), rng.getRandomFloat(-.1f, .1f) };
            rotations.push_back(r);
        }
    }

    // Create a sphere and add it to the scene
    Mesh* sphere = new Mesh();
    *sphere = Mesh::makeSphere(1.0f, 10, 20);
    scene.push_back(sphere);
    float sphereOffset = -6.f;
    float sphereStep = 0.1f;
    sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);

    auto start = std::chrono::high_resolution_clock::now();
    std::chrono::time_point<std::chrono::high_resolution_clock> end;
    int cycle = 0;

    bool running = true;
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();
#if MULTITHREADS
        ctx.clear();
#endif
        // Rotate each cube in the grid
        for (unsigned int i = 0; i < rotations.size(); i++)
            scene[i]->world = scene[i]->world * matrix::makeRotateXYZ(rotations[i].x, rotations[i].y, rotations[i].z);

        // Move the sphere back and forth
        sphereOffset += sphereStep;
        sphere->world = matrix::makeTranslation(sphereOffset, 0.f, -6.f);
        if (sphereOffset > 6.0f || sphereOffset < -6.0f) {
            sphereStep *= -1.f;
            if (++cycle % 2 == 0) {
                end = std::chrono::high_resolution_clock::now();
                std::cout << cycle / 2 << " :" << std::chrono::duration<double, std::milli>(end - start).count() << "ms\n";
                start = std::chrono::high_resolution_clock::now();
            }
        }

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;

#if MULTITHREADS
        for (auto& m : scene) {
            preprocessMesh(renderer, m, camera, ctx);
        }
        renderTiles(renderer, L, ctx);
#else
        for (auto& m : scene)
            render(renderer, m, camera, L);
#endif
        renderer.present();
    }

    for (auto& m : scene)
        delete m;
}

//heavy scene with 500 spheres
void scene3() {
    Renderer renderer;
    matrix camera = matrix::makeIdentity();
    Light L{ vec4(0.f, 1.f, 1.f, 0.f), colour(1.0f, 1.0f, 1.0f), colour(0.2f, 0.2f, 0.2f) };

#if MULTITHREADS
    int screenW = renderer.canvas.getWidth();
    int screenH = renderer.canvas.getHeight();
    RenderContext ctx(numThreads, screenW, screenH);
#endif

    std::vector<Mesh*> scene;
    const int numSpheres = 500;
    const float shellRadius = 20.0f;
    const float sphereScale = 1.5f;

    // Distribute spheres on a spherical surface using spherical coordinates
    for (int i = 0; i < numSpheres; ++i) {
        Mesh* m = new Mesh();
        *m = Mesh::makeSphere(sphereScale, 12, 24);
        float offset = 2.0f / numSpheres;
        float increment = 3.14159265f * (3.0f - sqrt(5.0f));
        float y = ((i * offset) - 1) + (offset / 2.0f);
        float r = sqrt(1 - y * y);
        float phi = i * increment;
        float x = cos(phi) * r;
        float z = sin(phi) * r;
        m->world = matrix::makeTranslation(x * shellRadius, y * shellRadius, z * shellRadius);
        scene.push_back(m);
    }

    auto start = std::chrono::high_resolution_clock::now();
    int cycle = 0;
    float totalRotation = 0.0f;
    const float rotationStep = 0.005f;

    bool running = true;
    while (running) {
        renderer.canvas.checkInput();
        renderer.clear();
#if MULTITHREADS
        ctx.clear();
#endif

        // Rotate the entire spherical shell around the camera
        matrix frameRot = matrix::makeRotateY(rotationStep) * matrix::makeRotateX(rotationStep * 0.5f);
        for (auto& m : scene) {
            m->world = frameRot * m->world;
        }

        totalRotation += rotationStep;
        if (totalRotation >= 0.2f * 3.14159265f) {
            totalRotation = 0.0f;
            cycle++;
            auto end = std::chrono::high_resolution_clock::now();
            double ms = std::chrono::duration<double, std::milli>(end - start).count();
            std::cout << "Cycle " << cycle << " (1/10 Rotation): " << ms << " ms\n";
            start = std::chrono::high_resolution_clock::now();
        }

        if (renderer.canvas.keyPressed(VK_ESCAPE)) break;

#if MULTITHREADS
        for (auto& m : scene) {
            preprocessMesh(renderer, m, camera, ctx);
        }
        renderTiles(renderer, L, ctx);
#else
        for (auto& m : scene)
            render(renderer, m, camera, L);
#endif
        renderer.present();
    }

    for (auto& m : scene) delete m;
}

// Entry point of the application
// No input variables
int main() {
    // Uncomment the desired scene function to run
    scene1();
    //scene2();
    //scene3();
    return 0;
}