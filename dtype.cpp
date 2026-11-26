//
//  dtype.cpp
//  WorldOf3D
//
//  Included by Matrix.mm (not compiled on its own).
//

#include "dtype.h"

dtype promote_types(dtype a, dtype b) {
    return type_rules[static_cast<int>(a)][static_cast<int>(b)];
}
