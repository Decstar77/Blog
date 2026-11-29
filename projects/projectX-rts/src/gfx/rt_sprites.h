#pragma once

#include "core/rt_defs.h"

#include <raylib.h>

/*
===============================================================================
Procedural pixel-art sprite bank (drop-in replaceable with PNG sheets later)
===============================================================================
*/
struct SpriteBank {
    Texture2D terrainGrass[4];
    Texture2D terrainDirt[4];
    Texture2D terrainMetal[4];
    Texture2D terrainCliff[4];

    Texture2D mineral[3]; // 0=full, 1=med, 2=low
    Texture2D geyser;

    Texture2D entitySprites[MAX_PLAYERS][Entity_KindCount];
    Texture2D scaffoldTile;
};

Color   team_color_primary( uint8_t playerId );
Color   team_color_dark( uint8_t playerId );

void    sprites_init( SpriteBank & bank );
void    sprites_shutdown( SpriteBank & bank );
