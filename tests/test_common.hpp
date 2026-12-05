#pragma once
#ifdef TINYNPU_USE_GTEST
#include <gtest/gtest.h>
#else
#include "minitest.hpp"
int main() { return minitest::run_all(); }
#endif