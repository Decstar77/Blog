#pragma once

#include "core/rt_defs.h"

#include <raylib.h>

/*
===============================================================================
Pixel-art Sprite Bank (PixelLab sheets + Wang autotiles + procedural fallbacks)
===============================================================================
*/
struct WangTileset {
    Texture2D sheet;
    Rectangle rects[16]; // index = (NW<<3)|(NE<<2)|(SW<<1)|SE (1=upper/grass, 0=lower/stone)
    bool      loaded;
};

struct DirectionalSpriteSheet {
    Texture2D teamSheets[MAX_PLAYERS];
    Rectangle dirRects[8]; // indexed by sim Entity::facing (0=E,1=SE,2=S,3=SW,4=W,5=NW,6=N,7=NE)
    int32_t   frameW;
    int32_t   frameH;
    bool      loaded;
};

struct SpriteBank {
    WangTileset            grassStoneWang;

    Texture2D              terrainGrass[4];
    Texture2D              terrainStone[4];
    Texture2D              terrainDirt[4];
    Texture2D              terrainMetal[4];
    Texture2D              terrainCliff[4];

    Texture2D              mineral[3]; // 0=full, 1=med, 2=low
    Texture2D              geyser;

    Texture2D              entitySprites[MAX_PLAYERS][Entity_KindCount];
    DirectionalSpriteSheet unitSheets[Entity_KindCount];
    Texture2D              scaffoldTile;
};

Color   team_color_primary( uint8_t playerId );
Color   team_color_dark( uint8_t playerId );

void    sprites_init( SpriteBank & bank );
void    sprites_shutdown( SpriteBank & bank );
