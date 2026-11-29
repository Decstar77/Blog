#pragma once

#include "core/rt_defs.h"
#include "gfx/rt_sprites.h"
#include "sim/rt_map.h"

#include <cstdint>
#include <raylib.h>

/*
===============================================================================
Shared Pixel-Art Map Terrain, Resource & Unit Rendering (RTSGame + RTSEditor)
===============================================================================
*/
void    render_draw_terrain_screen( const SpriteBank & sprites, const SimMap & map, float camX, float camY, float viewW, float viewH );
void    render_draw_terrain_world( const SpriteBank & sprites, const SimMap & map, int32_t minBx, int32_t minBy, int32_t maxBx, int32_t maxBy );

void    render_draw_mineral( const SpriteBank & sprites, int32_t buildX, int32_t buildY, int32_t amount, float offsetX, float offsetY, bool hovered );
void    render_draw_geyser( const SpriteBank & sprites, int32_t buildX, int32_t buildY, float offsetX, float offsetY, uint32_t animTick, uint32_t animSeed, bool hovered );
void    render_draw_unit_sprite( const SpriteBank & sprites, EntityKind kind, uint8_t owner, uint8_t facing, float cx, float cy, Color tint = WHITE );

void    render_draw_map_grid_world( int32_t minBx, int32_t minBy, int32_t maxBx, int32_t maxBy, bool showBuildGrid, bool showWalkClearance, const SimMap * map );
