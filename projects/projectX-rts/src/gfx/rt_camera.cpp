#include "gfx/rt_camera.h"

/*
==========================
==========================
*/
void camera_clamp( GameCamera & cam, float viewW, float viewH ) {
    float maxX = (float) MAP_WORLD_W - viewW;
    float maxY = (float) MAP_WORLD_H - viewH;
    if ( maxX < 0.0f ) {
        maxX = 0.0f;
    }
    if ( maxY < 0.0f ) {
        maxY = 0.0f;
    }
    if ( cam.x < 0.0f ) {
        cam.x = 0.0f;
    } else if ( cam.x > maxX ) {
        cam.x = maxX;
    }
    if ( cam.y < 0.0f ) {
        cam.y = 0.0f;
    } else if ( cam.y > maxY ) {
        cam.y = maxY;
    }
}

/*
==========================
==========================
*/
void camera_center_on( GameCamera & cam, float worldX, float worldY, float viewW, float viewH ) {
    cam.x = worldX - viewW * 0.5f;
    cam.y = worldY - viewH * 0.5f;
    camera_clamp( cam, viewW, viewH );
}
