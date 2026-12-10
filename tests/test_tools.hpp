#pragma once
#include <doctest/doctest.h>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>

// The comparisons of the tests within a tolerance. Each gives a
// comparison_t, checked as CHECK(within_ulps (value, expected, 4)): when it
// fails, doctest prints its description, both values in hexadecimal and in
// decimal with all their digits, and the tolerance. (A comparison written
// value == something prints the value with doctest's 6 digits, and a
// function giving a bool prints "false".) Equal values, infinities
// included, are always within the tolerance; a NaN never is: check it with
// std::isnan.

// The result of a comparison, and its description.
    struct
comparison_t
{
        bool
    success;
        std::string
    description;

        explicit
    operator bool () const noexcept
    {
        return success;
    }
};

    template <>
    struct
doctest::StringMaker <comparison_t>
{
        static doctest::String
    convert (comparison_t const& comparison)
    {
        return comparison.description.c_str ();
    }
};

    namespace
test_tools_detail
{
    // x in hexadecimal, exact, and in decimal with the digits that identify
    // it, e.g. "0x1.0000000000119p+0 (1.0000000000010001)".
        inline std::string
    printed (long double x)
    {
            char
        buffer [128];
        std::snprintf (
              buffer
            , sizeof buffer
            , "%La (%.*Lg)"
            , x
            , std::numeric_limits <long double>::max_digits10
            , x
        );
        return buffer;
    }
        template <std::floating_point T>
            requires (not std::same_as <T, long double>)
        std::string
    printed (T x)
    {
            char
        buffer [128];
        std::snprintf (
              buffer
            , sizeof buffer
            , "%a (%.*g)"
            , static_cast <double> (x)
            , std::numeric_limits <T>::max_digits10
            , static_cast <double> (x)
        );
        return buffer;
    }

        template <std::floating_point T>
        comparison_t
    compare (
          T const& value
        , T const& expected
        , T const& tolerance
        , std::string const& tolerance_description
    ){
            using std::abs, std::isfinite;
        // Unequal values: both finite (the tolerance relative to an infinite
        // value is infinite).
            bool const
        success = value == expected
            or (
                    isfinite (value)
                and isfinite (expected)
                and abs (value - expected) <= tolerance
            );
        return {
              success
            , "value " + printed (value)
                + ", expected " + printed (expected)
                + ", difference " + printed (value - expected)
                + ", tolerance " + tolerance_description
                + " = " + printed (tolerance)
        };
    }
} // namespace test_tools_detail

// value is expected within ulps units in the last place of the larger of
// the two: |value - expected| <= ulps epsilon max (|value|, |expected|).
    template <std::floating_point T>
    comparison_t
within_ulps (T const& value, std::type_identity_t <T> const& expected, int ulps)
{
        using std::abs, std::max;
    return test_tools_detail::compare (
          value
        , expected
        , static_cast <T> (ulps) * std::numeric_limits <T>::epsilon ()
            * max (abs (value), abs (expected))
        , std::to_string (ulps) + " ulps"
    );
}

// value is expected within a relative tolerance, and an absolute one where
// expected can be 0: |value - expected| <= absolute + relative max (|value|,
// |expected|).
    template <std::floating_point T>
    comparison_t
within_relative (
      T const& value
    , std::type_identity_t <T> const& expected
    , std::type_identity_t <T> const& relative
    , std::type_identity_t <T> const& absolute = 0
){
        using std::abs, std::max;
    return test_tools_detail::compare (
          value
        , expected
        , absolute + relative * max (abs (value), abs (expected))
        , "relative " + test_tools_detail::printed (relative)
            + ", absolute " + test_tools_detail::printed (absolute)
    );
}

// Half a unit of the last of the significant digits of v, as printed (e.g.
// by SUPCRT92, with 6): the largest rounding error of a printed value. Zero
// for zero, which is printed exactly.
    template <std::floating_point T>
    T
half_unit (T const& v, int digits)
{
        using std::abs, std::floor, std::log10, std::pow;
    if (v == 0)
    {
        return 0;
    }
    return static_cast <T> (0.5)
        * pow (static_cast <T> (10), floor (log10 (abs (v))) - (digits - 1));
}

// value is a printed value, with the given number of significant digits,
// within its rounding: |value - printed| <= half_unit (printed, digits).
    template <std::floating_point T>
    comparison_t
within_half_unit (
      T const& value
    , std::type_identity_t <T> const& printed
    , int digits
){
    return test_tools_detail::compare (
          value
        , printed
        , half_unit (printed, digits)
        , "half a unit of " + std::to_string (digits) + " digits"
    );
}

// x converted to T, an arithmetic type, which the compiler cannot know: the
// results are computed at run time, as in the std:: functions they are
// compared with.
    template <class T, class Number>
    requires std::is_arithmetic_v <T>
    T
opaque (Number const& x)
{
        volatile T
    v = static_cast <T> (x);
    return v;
}

// The tools of these tests: checks of the functions and of their derivatives,
// and of the mixed types.
#include <calculisto/automatic_differentiation/automatic_differentiation.hpp>
    using namespace calculisto::automatic_differentiation;
#include <array>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <numbers>
#include <utility>

// Tools to check the functions, with Real the floating-point type of the
// values: the value of the result must be that of the std:: function, and its
// differentials must be the partial derivatives, computed independently in the
// tests, within a few ulps.

// The tolerance of the derivatives, in ulps.
    inline constexpr int
derivative_ulps = 4;

    namespace
function_checks
{
    // The seeds of the shared differential, one per argument.
        inline constexpr std::array
    shared_seeds { -3., 0.5, 5. };

    // The argument number I of the function, of K: if bit I of Mask is set, a
    // dual with K + 2 differentials: 2 in slot I, so that slot I of the result
    // is twice the partial derivative I, and a seed in the shared slot K, so
    // that slot K of the result sums the terms of several arguments (the
    // chain rule). Slot K + 1 is zero in every argument, and must stay so,
    // even where a partial derivative is infinite or NaN. The value x
    // otherwise.
        template <unsigned Mask, std::size_t I, std::size_t K, class Real>
        auto
    argument (Real x)
    {
        static_assert (K <= shared_seeds.size ());
        if constexpr ((Mask >> I) & 1u)
        {
                auto
            a = dual_t <K + 2, Real> { x };
            a.differentials[I] = 2;
            a.differentials[K] = static_cast <Real> (shared_seeds[I]);
            return a;
        }
        else
        {
            return x;
        }
    }

    // Checks f at x, with the arguments selected by Mask being duals and the
    // others values: partials are the partial derivatives of f at x.
        template <
              unsigned Mask
            , class F
            , class Real
            , std::size_t K
            , std::size_t... I
        >
        void
    check_function_mask (
          F f
        , std::array <Real, K> const& x
        , std::array <Real, K> const& partials
        , std::index_sequence <I...>
    ){
        INFO ("Duals: mask ", Mask);
            auto const
        r = f (argument <Mask, I, K> (x[I])...);
        static_assert (std::same_as <decltype (r), dual_t <K + 2, Real> const>);
        CHECK(r.value == f (x[I]...));
            auto
        shared = Real {};
            auto
        magnitude = Real {};
        for (std::size_t i = 0; i < K; ++i)
        {
            INFO ("Partial derivative ", i);
            if ((Mask >> i) & 1u)
            {
                CHECK(within_ulps <Real> (
                      r.differentials[i]
                    , 2 * partials[i]
                    , derivative_ulps
                ));
                    auto const
                term = static_cast <Real> (shared_seeds[i]) * partials[i];
                shared += term;
                magnitude += std::abs (term);
            }
            else
            {
                CHECK(r.differentials[i] == 0);
            }
        }
        // The terms may cancel: the error is relative to their magnitude.
        INFO ("Shared differential");
            auto const
        tolerance = derivative_ulps * magnitude
            * std::numeric_limits <Real>::epsilon ();
        CHECK(within_relative (r.differentials[K], shared, Real {}, tolerance));
        CHECK(r.differentials[K + 1] == 0);
    }

        template <class F, class Real, std::size_t K, std::size_t... M>
        void
    check_function_all_masks (
          F f
        , std::array <Real, K> const& x
        , std::array <Real, K> const& partials
        , std::index_sequence <M...>
    ){
        // Mask 0, where no argument is a dual, is not checked.
        (check_function_mask <M + 1> (
              f
            , x
            , partials
            , std::make_index_sequence <K> {}
        ), ...);
    }
} // namespace function_checks

    namespace
second_order_checks
{
    // The argument number I of the function, of K: if bit I of Mask is set,
    // the independent variable number I at both levels of a nested dual, the
    // value x otherwise.
        template <unsigned Mask, std::size_t I, std::size_t K, class Real>
        auto
    argument (Real x)
    {
        if constexpr ((Mask >> I) & 1u)
        {
            return independent_variable <K, dual_t <K, Real>> (
                  independent_variable <K, Real> (x, I)
                , I
            );
        }
        else
        {
            return x;
        }
    }

    // Checks f at x, with the arguments selected by Mask being nested duals
    // and the others values: partials and second_partials are the first and
    // second partial derivatives of f at x.
        template <
              unsigned Mask
            , class F
            , class Real
            , std::size_t K
            , std::size_t... I
        >
        void
    check_function_mask (
          F f
        , std::array <Real, K> const& x
        , std::array <Real, K> const& partials
        , std::array <std::array <Real, K>, K> const& second_partials
        , std::index_sequence <I...>
    ){
        INFO ("Nested duals: mask ", Mask);
            auto const
        r = f (argument <Mask, I, K> (x[I])...);
        static_assert (
            std::same_as <decltype (r), dual_t <K, dual_t <K, Real>> const>
        );
        CHECK(r.value.value == f (x[I]...));
        // The second derivatives are accurate relative to the size of the
        // terms they are made of, not to their own value where they are much
        // smaller (see dual_value_type): they are compared within a few ulps
        // of the largest second partial derivative.
            auto
        scale = Real {};
        for (auto const& row: second_partials)
        {
            for (auto const& second_partial: row)
            {
                scale = std::max (scale, std::abs (second_partial));
            }
        }
            auto const
        tolerance =
            derivative_ulps * std::numeric_limits <Real>::epsilon () * scale;
            constexpr auto
        is_dual_argument = [] (std::size_t i)
        {
            return ((Mask >> i) & 1u) != 0;
        };
        for (std::size_t i = 0; i < K; ++i)
        {
                auto const
            partial = is_dual_argument (i) ? partials[i] : Real {};
            INFO ("Partial derivative ", i);
            CHECK(within_ulps <Real> (
                  r.value.differentials[i]
                , partial
                , derivative_ulps
            ));
            CHECK(within_ulps <Real> (
                  r.differentials[i].value
                , partial
                , derivative_ulps
            ));
            for (std::size_t j = 0; j < K; ++j)
            {
                    auto const&
                computed = r.differentials[i].differentials[j];
                INFO ("Second partial derivative ", i, " ", j);
                if (is_dual_argument (i) and is_dual_argument (j))
                {
                    CHECK(within_relative (
                          computed
                        , second_partials[i][j]
                        , Real {}
                        , tolerance
                    ));
                }
                else
                {
                    CHECK(computed == 0);
                }
            }
        }
    }

        template <class F, class Real, std::size_t K, std::size_t... M>
        void
    check_function_all_masks (
          F f
        , std::array <Real, K> const& x
        , std::array <Real, K> const& partials
        , std::array <std::array <Real, K>, K> const& second_partials
        , std::index_sequence <M...>
    ){
        (check_function_mask <M + 1> (
              f
            , x
            , partials
            , second_partials
            , std::make_index_sequence <K> {}
        ), ...);
    }
} // namespace second_order_checks

// Checks f, a function of K arguments, at x, with partials its partial
// derivatives there: with each combination of duals and values as arguments.
    template <class F, class Real, std::size_t K>
    void
check_function (
      F f
    , std::array <Real, K> const& x
    , std::array <Real, K> const& partials
){
    INFO ("At x[0] = ", x[0]);
    function_checks::check_function_all_masks (
          f
        , x
        , partials
        , std::make_index_sequence <(1u << K) - 1> {}
    );
}

// The same, with second_partials the second partial derivatives of f at x:
// also with nested duals.
    template <class F, class Real, std::size_t K>
    void
check_function (
      F f
    , std::array <Real, K> const& x
    , std::array <Real, K> const& partials
    , std::array <std::array <Real, K>, K> const& second_partials
){
    check_function (f, x, partials);
    INFO ("At x[0] = ", x[0]);
    second_order_checks::check_function_all_masks (
          f
        , x
        , partials
        , second_partials
        , std::make_index_sequence <(1u << K) - 1> {}
    );
}

// Checks f, a function of one argument, at each of the points converted to
// Real, with derivative and second_derivative its derivatives: with duals,
// and with nested duals for the second derivative.
    template <class Real, class F, class D, class D2>
    void
check_unary_function (
      F f
    , D derivative
    , D2 second_derivative
    , std::initializer_list <double> points
){
    for (auto const point: points)
    {
            auto const
        x = opaque <Real> (point);
        check_function (f, std::array { x }, std::array { derivative (x) });
        INFO ("Second derivative at x = ", x);
            auto const
        r = f (independent_variable <1, dual_t <1, Real>> (
              independent_variable <1, Real> (x, 0)
            , 0
        ));
        static_assert (
            std::same_as <decltype (r), dual_t <1, dual_t <1, Real>> const>
        );
        CHECK(r.value.value == f (x));
        CHECK(within_ulps <Real> (
              r.value.differentials[0]
            , derivative (x)
            , derivative_ulps
        ));
        CHECK(within_ulps <Real> (
              r.differentials[0].value
            , derivative (x)
            , derivative_ulps
        ));
        CHECK(within_ulps <Real> (
              r.differentials[0].differentials[0]
            , second_derivative (x)
            , derivative_ulps
        ));
    }
}

// The functions to check, callable with values and with duals.
#define FUNCTION(name)                                                        \
    [] (auto const&... arguments)                                             \
    {                                                                         \
        using std::name;                                                      \
        return name (arguments...);                                           \
    }

// Arguments of different types, for the tests of the mixed types: the value
// of x, and x converted to Result, a dual with dual_cast and a number to the
// floating-point type at the bottom of Result.
    template <class T>
    struct
bottom
{
        using
    type = T;
};
    template <std::size_t N, class T>
    struct
bottom <dual_t <N, T>>
{
        using
    type = typename bottom <T>::type;
};
    template <class T>
    using
bottom_t = typename bottom <T>::type;
    template <class X>
    auto
value_of (X const& x)
{
    if constexpr (requires { x.differentials; })
    {
        return x.value;
    }
    else
    {
        return x;
    }
}
    template <class Result, class X>
    auto
converted (X const& x)
{
    if constexpr (requires { x.differentials; })
    {
        return dual_cast <Result> (x);
    }
    else
    {
        return static_cast <bottom_t <Result>> (x);
    }
}

// a and b are equal, and so are their differentials at each level: unlike
// a == b, which compares the values only.
    template <class T>
    bool
identical (T const& a, T const& b)
{
    if constexpr (requires { a.differentials; })
    {
        if (not identical (a.value, b.value))
        {
            return false;
        }
        for (std::size_t i = 0; i < a.differentials.size (); ++i)
        {
            if (not identical (a.differentials[i], b.differentials[i]))
            {
                return false;
            }
        }
        return true;
    }
    else
    {
        return a == b;
    }
}

// dual_cast converts to the types of the same structure: floating-point
// types for a dual of a floating-point type, duals of the same number of
// differentials for a dual of duals.
    template <class D, class U>
    concept
has_dual_cast = requires (D const& d) { dual_cast <U> (d); };

// Checks that f, with arguments of different types, gives a dual of the type
// of f of their values, equal to f of the arguments converted to that type:
// as with numbers, the arguments are converted first.
    template <class F, class... X>
    void
check_mixed (F f, X const&... arguments)
{
        using
    result_t = decltype (f (value_of (arguments)...));
        auto const
    r = f (arguments...);
    static_assert (std::same_as <decltype (r), dual_t <2, result_t> const>);
    CHECK(identical (r, f (converted <result_t> (arguments)...)));
}
