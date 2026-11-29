#pragma once

#include "core/rt_defs.h"
#include "game/rt_input.h"
#include "gfx/rt_camera.h"
#include "gfx/rt_sprites.h"
#include "sim/rt_sim.h"

#include <raylib.h>

/*
===============================================================================
640x360 Pixel-Art Renderer (2.5D Oblique Y-Sorted World + VFX)
===============================================================================
*/
constexpr int32_t MAX_VFX_PARTICLES = 128;

struct VfxParticle {
    bool    active;
    bool    isExplosion;
    float   x;
    float   y;
    float   vx;
    float   vy;
    float   life;
    float   maxLife;
    Color   color;
};

struct RenderContext {
    RenderTexture2D canvas;
    SpriteBank      sprites;
    VfxParticle     particles[MAX_VFX_PARTICLES];
    uint32_t        lastConsumedEventIdx;
};

void        render_init( RenderContext & rc );
void        render_shutdown( RenderContext & rc );
Rectangle   render_get_present_rect();
Vector2     render_screen_to_virtual( Vector2 screenPos );

void        render_update_vfx( RenderContext & rc, const SimState & sim, float dt );
void        render_world( const RenderContext & rc, const SimState & sim, const InputState & input, const GameCamera & cam, float interpAlpha, Vector2 mouseVirtual );
void        render_present( const RenderContext & rc );
