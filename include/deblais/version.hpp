// SPDX-License-Identifier: MIT OR Apache-2.0

/**
 * @file version.hpp
 * @brief Version of the library.
 */
#ifndef DEBLAIS_VERSION_HPP
#define DEBLAIS_VERSION_HPP

/** @brief Major version. */
#define DEBLAIS_VERSION_MAJOR 1
/** @brief Minor version. */
#define DEBLAIS_VERSION_MINOR 4
/** @brief Patch version. */
#define DEBLAIS_VERSION_PATCH 2
/** @brief Version as a string, "major.minor.patch". */
#define DEBLAIS_VERSION_STRING "1.4.2"

namespace deblais {
  /** @brief Version of the library, "major.minor.patch". */
  inline constexpr const char* version = DEBLAIS_VERSION_STRING;
}  // namespace deblais

#endif
