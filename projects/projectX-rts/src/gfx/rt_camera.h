#pragma once

#include "core/rt_defs.h"

/*
===============================================================================
Shared 2D World Camera (used by RTSGame and RTSEditor)
===============================================================================
*/
struct GameCamera {
    float x;
    float y;
};

void    camera_clamp( GameCamera & cam, float viewW = (float) VIRTUAL_W, float viewH = (float) VIEWPORT_H );
void    camera_center_on( GameCamera & cam, float worldX, float worldY, float viewW = (float) VIRTUAL_W, float viewH = (float) VIEWPORT_H );
