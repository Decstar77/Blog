#pragma once

struct Vec2 {
    float x;
    float y;
};

float   random_uniform(); // [0, 1]
float   random_uniform( float min, float max );
float   random_normal(); // [mean=0, std = 1]
int     random_int( int max );



