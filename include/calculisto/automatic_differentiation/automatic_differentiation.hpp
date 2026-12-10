#pragma once
#include <array>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>

    namespace
calculisto::automatic_differentiation
{
// Everything is constexpr. The functions of <cmath> become usable in constant
// expressions where the functions of std they call are (from C++23 and C++26,
// as the standard libraries follow). Everything is noexcept, except
// independent_variable, which throws std::out_of_range for an index out of
// range: the functions accept every argument, giving NaN where the result
// isn't defined, as for numbers.

// Whether a type is a dual_t, ignoring its cv-qualifiers, as std::is_array
// for arrays.
    template <class X>
    struct
is_dual : std::false_type {};
    template <class X>
    inline constexpr bool
is_dual_v = is_dual <X>::value;

// The types a dual can be made of: the floating-point types, and the duals,
// for higher derivatives (dual_t <N, dual_t <M>> gives the second
// derivatives). Not the integer types: the derivatives would be truncated.
// The higher derivatives are the derivatives of the formulas of the first
// derivatives below, computed with their rounding: accurate relative to the
// size of the terms they are made of, but not relative to their own value
// where they are much smaller than these terms. For example, the second
// derivative of hypot (x, y) with respect to x is computed as
// (h^2 - x^2) / h^3, with h = hypot (x, y), which cancels where |x| >> |y|.
    template <class T>
    concept
dual_value_type = std::floating_point <T> or is_dual_v <T>;

// A number with its differentials with respect to N independent variables.
// It is an aggregate, like std::array: dual_t <N> {} is zero, dual_t <N> { x }
// is the constant x, and an independent variable is made with
// independent_variable. Unlike std::array, the differentials have a default
// member initializer, so that the constant x can be written dual_t <N> { x }
// without a warning about the missing initializer (-Wextra): default
// initialization (dual_t <N> d;) leaves the value indeterminate, like that of
// a double, but the differentials are zero.
    template <std::size_t N, dual_value_type T = double>
    struct
dual_t
{
        using
    value_type = T;
        using
    differentials_type = std::array <T, N>;

        value_type
    value;
        differentials_type
    differentials {};
};

    template <class T, std::size_t N>
dual_t (T, std::array <T, N>) -> dual_t <N, T>;

    template <std::size_t N, class T>
    struct
is_dual <dual_t <N, T>> : std::true_type {};
    template <std::size_t N, class T>
    struct
is_dual <dual_t <N, T> const> : std::true_type {};
    template <std::size_t N, class T>
    struct
is_dual <dual_t <N, T> volatile> : std::true_type {};
    template <std::size_t N, class T>
    struct
is_dual <dual_t <N, T> const volatile> : std::true_type {};

    namespace
detail
{
    // The floating-point type at the bottom of T: T itself, or that of the
    // value of a dual.
        template <class T>
        struct
    floating_point_type
    {
            using
        type = T;
    };
        template <std::size_t N, class T>
        struct
    floating_point_type <dual_t <N, T>>
    {
            using
        type = typename floating_point_type <T>::type;
    };
        template <class T>
        using
    floating_point_type_t = typename floating_point_type <T>::type;

    // The value of x at the bottom: x itself, or that of the value of a dual.
        template <class T>
        constexpr floating_point_type_t <T>
    floating_point_value (T const& x) noexcept
    {
        if constexpr (is_dual_v <T>)
        {
            return floating_point_value (x.value);
        }
        else
        {
            return x;
        }
    }

    // T and U are both floating-point types, or both duals with the same
    // number of differentials, of types with the same structure: a dual
    // combines only with the duals of the same independent variables at each
    // level.
        template <class T, class U>
        constexpr bool
    same_structure = std::floating_point <T> and std::floating_point <U>;

        template <std::size_t N, class T, class U>
        constexpr bool
    same_structure <dual_t <N, T>, dual_t <N, U>> = same_structure <T, U>;

    // x is zero, and so are its differentials at each level: unlike x == 0,
    // which compares the value only.
        template <class T>
        constexpr bool
    is_exactly_zero (T const& x) noexcept
    {
        if constexpr (is_dual_v <T>)
        {
            if (not is_exactly_zero (x.value))
            {
                return false;
            }
            for (auto const& d: x.differentials)
            {
                if (not is_exactly_zero (d))
                {
                    return false;
                }
            }
            return true;
        }
        else
        {
            return x == 0;
        }
    }

    // The differentials computed element-wise: f applied to the elements of
    // the same index of the differentials given.
        template <class F, class D, std::size_t N, class... E>
        constexpr auto
    elementwise (
          F f
        , std::array <D, N> const& differentials
        , std::array <E, N> const&... others
    ) noexcept
    {
            using
        result_t = decltype (f (differentials[0], others[0]...));
            auto
        r = std::array <result_t, N> {};
        for (std::size_t i = 0; i < N; ++i)
        {
            r[i] = f (differentials[i], others[i]...);
        }
        return r;
    }

    // The differentials transformed by f, applied to each of them, except
    // the zero ones, which stay zero, even where f would multiply them by an
    // infinite or NaN factor (e.g. that of sqrt at 0): a constant doesn't
    // change a derivative, as in pow.
        template <class D, std::size_t N, class F>
        constexpr auto
    transform_differentials (
          std::array <D, N> const& differentials
        , F f
    ) noexcept
    {
            using
        result_t = decltype (f (differentials[0]));
            auto
        r = std::array <result_t, N> {};
        for (std::size_t i = 0; i < N; ++i)
        {
            if (not is_exactly_zero (differentials[i]))
            {
                r[i] = f (differentials[i]);
            }
        }
        return r;
    }

    // The numbers a dual combines with: those of the arithmetic types. Not any
    // type that combines with the value, such as an array type whose
    // operators combine its elements with any type, which would make an array
    // of duals times a dual ambiguous.
        template <class T>
        concept
    arithmetic = std::is_arithmetic_v <T>;
} // namespace detail

// The independent variable number index (counting from zero) among N, with
// the given value: its differential with respect to itself is one, and the
// others are zero. Throws std::out_of_range if index >= N. As for dual_t, T
// is double unless given: it is not deduced from the value, so that
// independent_variable <N> (2, 0) is not a dual of int. For the second
// derivatives, the value is itself an independent variable:
// independent_variable <N, dual_t <N>> (independent_variable <N> (x, i), i).
    template <std::size_t N, dual_value_type T = double>
    constexpr dual_t <N, T>
independent_variable (std::type_identity_t <T> value, std::size_t index)
{
        auto
    r = dual_t <N, T> { value };
    r.differentials.at (index) = T { 1 };
    return r;
}

// The dual a with its value and differentials converted to U: dual_t has no
// converting constructor. U has the structure of T: a floating-point type if
// T is one, a dual of the same number of differentials if T is one.
    template <dual_value_type U, std::size_t N, class T>
    requires detail::same_structure <T, U>
    constexpr dual_t <N, U>
dual_cast (dual_t <N, T> const& a) noexcept
{
        auto const
    convert = [] (T const& x) -> U
    {
        if constexpr (std::floating_point <U>)
        {
            return static_cast <U> (x);
        }
        else
        {
            return dual_cast <typename U::value_type> (x);
        }
    };
        auto
    r = dual_t <N, U> { convert (a.value) };
    for (std::size_t i = 0; i < N; ++i)
    {
        r.differentials[i] = convert (a.differentials[i]);
    }
    return r;
}

// The functions of several arguments below take any combination of duals and
// numbers, with at least one dual.
    namespace
detail
{
    // The value of x: that of a dual, or x itself, a number.
        template <class X>
        constexpr auto
    value_of (X const& x) noexcept
    {
        if constexpr (is_dual_v <X>)
        {
            return x.value;
        }
        else
        {
            return x;
        }
    }

    // x converted for a function whose result is of type Result: a dual to a
    // dual of Result, a number to the floating-point type at the bottom of
    // Result.
        template <class Result, class X>
        constexpr auto
    convert (X const& x) noexcept
    {
        if constexpr (is_dual_v <X>)
        {
            return dual_cast <Result> (x);
        }
        else
        {
            return static_cast <floating_point_type_t <Result>> (x);
        }
    }

    // The number of differentials of X: N for a dual_t <N, T>, 0 for a
    // number.
        template <class X>
        constexpr std::size_t
    differentials_count = 0;

        template <std::size_t N, class T>
        constexpr std::size_t
    differentials_count <dual_t <N, T>> = N;

    // X and Y combine as arguments of a function: one of them is a number, or
    // both are duals of the same structure.
        template <class X, class Y>
        constexpr bool
    compatible = not is_dual_v <X> or not is_dual_v <Y>;

        template <std::size_t N, class T, class U>
        constexpr bool
    compatible <dual_t <N, T>, dual_t <N, U>> = same_structure <T, U>;

        template <class... X>
        constexpr bool
    all_compatible = true;

        template <class X, class... Y>
        constexpr bool
    all_compatible <X, Y...> = (compatible <X, Y> and ...)
        and all_compatible <Y...>;

    // The arguments of a function of duals and numbers: at least one dual,
    // numbers of the arithmetic types, and duals of the same structure.
        template <class... X>
        concept
    dual_arguments = (is_dual_v <X> or ...)
        and ((is_dual_v <X> or arithmetic <X>) and ...)
        and all_compatible <X...>;

    // The number of differentials of the duals among X, which is the same
    // for all of them.
        template <class... X>
        constexpr std::size_t
    common_differentials_count = (differentials_count <X> | ...);

    // The term of the differentials of a function for one of its arguments,
    // x: its differentials, each transformed by f, or nothing for a number.
        struct
    no_term_t
    {};

        template <class D, class F>
        struct
    term_t
    {
            D const&
        differentials;
            F
        f;
    };

        template <class X, class F>
        constexpr auto
    term (X const& x, F f) noexcept
    {
        if constexpr (is_dual_v <X>)
        {
            return term_t <typename X::differentials_type, F> {
                  x.differentials
                , f
            };
        }
        else
        {
            return no_term_t {};
        }
    }

    // The differentials of a function of several arguments, from the terms of
    // its arguments: for each differential, the sum of the terms, skipping
    // those whose differential is zero, as in transform_differentials, and
    // assigning the first term rather than adding it to zero, which would
    // turn a -0 into +0.
        template <class Result, std::size_t N, class... Term>
        constexpr std::array <Result, N>
    combine_terms (Term const&... terms) noexcept
    {
            auto
        r = std::array <Result, N> {};
        for (std::size_t i = 0; i < N; ++i)
        {
                auto
            first = true;
                auto const
            add = [&] <class T> (T const& t)
            {
                if constexpr (not std::same_as <T, no_term_t>)
                {
                    if (not is_exactly_zero (t.differentials[i]))
                    {
                        if (first)
                        {
                            r[i] = t.f (t.differentials[i]);
                            first = false;
                        }
                        else
                        {
                            r[i] += t.f (t.differentials[i]);
                        }
                    }
                }
            };
            (add (terms), ...);
        }
        return r;
    }

    // The quotient n of x by y, an integer, from the remainder r = x - n y.
        template <class X, class Y, class R>
        constexpr auto
    quotient (X const& x, Y const& y, R const& r) noexcept
    {
            using std::round;
            auto const
        x_value = floating_point_value (value_of (x));
            auto const
        y_value = floating_point_value (value_of (y));
        return round ((x_value - floating_point_value (r)) / y_value);
    }
} // namespace detail

// Comparisons compare the values only, like those of a number, so that code
// branching on a dual takes the same branch as with its value. The operators
// with a number on the left are rewritten from these ones. The number is
// converted explicitly, as for numbers, but without the warning about the
// conversion, which would be in this header rather than in the code using it.
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr bool
operator == (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
    return a.value == b.value;
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr bool
operator == (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    common_t = std::common_type_t <detail::floating_point_type_t <T>, U>;
    return a.value == static_cast <common_t> (b);
}
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr auto
operator <=> (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
    return a.value <=> b.value;
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator <=> (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    common_t = std::common_type_t <detail::floating_point_type_t <T>, U>;
    return a.value <=> static_cast <common_t> (b);
}

    template <std::size_t N, class T>
    constexpr auto
operator + (dual_t <N, T> a) noexcept
{
    return a;
}
    template <std::size_t N, class T>
    constexpr auto
operator - (dual_t <N, T> const& a) noexcept
{
    return dual_t {
          -a.value
        , detail::elementwise (
              [] (auto const& d) { return -d; }
            , a.differentials
          )
    };
}

// Arithmetic with a dual of another type, or with a number, gives a dual of
// the type of the result of the arithmetic on the values, e.g. a dual of
// float times a double is a dual of double. As in the arithmetic on numbers,
// the arguments are converted to that type first: result_t below.
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator + (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    result_t = decltype (a.value + b);
        auto const
    x = dual_cast <result_t> (a);
    return dual_t {
          x.value + static_cast <detail::floating_point_type_t <result_t>> (b)
        , x.differentials
    };
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator + (U const& a, dual_t <N, T> const& b) noexcept
{
        using
    result_t = decltype (a + b.value);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t {
          static_cast <detail::floating_point_type_t <result_t>> (a) + y.value
        , y.differentials
    };
}
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr auto
operator + (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
        using
    result_t = decltype (a.value + b.value);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t { 
          x.value + y.value
        , detail::elementwise (
              [] (auto const& d, auto const& e) { return d + e; }
            , x.differentials
            , y.differentials
          )
    };
}

    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator - (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    result_t = decltype (a.value - b);
        auto const
    x = dual_cast <result_t> (a);
    return dual_t {
          x.value - static_cast <detail::floating_point_type_t <result_t>> (b)
        , x.differentials
    };
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator - (U const& a, dual_t <N, T> const& b) noexcept
{
        using
    result_t = decltype (a - b.value);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t {
          static_cast <detail::floating_point_type_t <result_t>> (a) - y.value
        , detail::elementwise (
              [] (auto const& d) { return -d; }
            , y.differentials
          )
    };
}
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr auto
operator - (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
        using
    result_t = decltype (a.value - b.value);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t { 
          x.value - y.value
        , detail::elementwise (
              [] (auto const& d, auto const& e) { return d - e; }
            , x.differentials
            , y.differentials
          )
    };
}

    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator * (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    result_t = decltype (a.value * b);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    s = static_cast <detail::floating_point_type_t <result_t>> (b);
    return dual_t {
          x.value * s
        , detail::elementwise (
              [&] (auto const& d) { return d * s; }
            , x.differentials
          )
    };
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator * (U const& a, dual_t <N, T> const& b) noexcept
{
        using
    result_t = decltype (a * b.value);
        auto const
    s = static_cast <detail::floating_point_type_t <result_t>> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t {
          s * y.value
        , detail::elementwise (
              [&] (auto const& d) { return d * s; }
            , y.differentials
          )
    };
}
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr auto
operator * (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
        using
    result_t = decltype (a.value * b.value);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t { 
          x.value * y.value
        , detail::elementwise (
              [&] (auto const& d, auto const& e)
              {
                  return d * y.value + e * x.value;
              }
            , x.differentials
            , y.differentials
          )
    };
}

    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator / (dual_t <N, T> const& a, U const& b) noexcept
{
        using
    result_t = decltype (a.value / b);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    s = static_cast <detail::floating_point_type_t <result_t>> (b);
    return dual_t { 
          x.value / s
        , detail::elementwise (
              [&] (auto const& d) { return d / s; }
            , x.differentials
          )
    };
}
    template <std::size_t N, class T, detail::arithmetic U>
    constexpr auto
operator / (U const& a, dual_t <N, T> const& b) noexcept
{
        using
    result_t = decltype (a / b.value);
        auto const
    s = static_cast <detail::floating_point_type_t <result_t>> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t { 
          s / y.value
        , detail::elementwise (
              [&] (auto const& d) { return -d * s / y.value / y.value; }
            , y.differentials
          )
    };
}
    template <std::size_t N, class T, class U>
    requires detail::same_structure <T, U>
    constexpr auto
operator / (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept
{
        using
    result_t = decltype (a.value / b.value);
        auto const
    x = dual_cast <result_t> (a);
        auto const
    y = dual_cast <result_t> (b);
    return dual_t { 
          x.value / y.value
        , detail::elementwise (
              [&] (auto const& d, auto const& e)
              {
                  return (d * y.value - e * x.value) / y.value / y.value;
              }
            , x.differentials
            , y.differentials
          )
    };
}

// Compound assignment, with a number or a dual of the same structure: as for
// numbers, a op= b is a op b, computed in the type of the result, converted to
// the type of a. Without the warning about the conversion, which would be in
// this header rather than in the code using it.
    template <std::size_t N, class T, class U>
    requires requires (dual_t <N, T> const& a, U const& b)
    {
        dual_cast <T> (a + b);
    }
    constexpr dual_t <N, T>&
operator += (dual_t <N, T>& a, U const& b) noexcept
{
    a = dual_cast <T> (a + b);
    return a;
}
    template <std::size_t N, class T, class U>
    requires requires (dual_t <N, T> const& a, U const& b)
    {
        dual_cast <T> (a - b);
    }
    constexpr dual_t <N, T>&
operator -= (dual_t <N, T>& a, U const& b) noexcept
{
    a = dual_cast <T> (a - b);
    return a;
}
    template <std::size_t N, class T, class U>
    requires requires (dual_t <N, T> const& a, U const& b)
    {
        dual_cast <T> (a * b);
    }
    constexpr dual_t <N, T>&
operator *= (dual_t <N, T>& a, U const& b) noexcept
{
    a = dual_cast <T> (a * b);
    return a;
}
    template <std::size_t N, class T, class U>
    requires requires (dual_t <N, T> const& a, U const& b)
    {
        dual_cast <T> (a / b);
    }
    constexpr dual_t <N, T>&
operator /= (dual_t <N, T>& a, U const& b) noexcept
{
    a = dual_cast <T> (a / b);
    return a;
}

    template <std::size_t N, class T>
    constexpr auto
acos (dual_t <N, T> const& a) noexcept
{
        using std::acos, std::sqrt;
    // (1 - x) (1 + x) rather than 1 - x^2, which cancels near |x| = 1.
        auto const
    root = sqrt ((1 - a.value) * (1 + a.value));
    return dual_t {
          acos (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return -d / root; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
asin (dual_t <N, T> const& a) noexcept
{
        using std::asin, std::sqrt;
    // (1 - x) (1 + x) rather than 1 - x^2, which cancels near |x| = 1.
        auto const
    root = sqrt ((1 - a.value) * (1 + a.value));
    return dual_t {
          asin (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / root; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
atan (dual_t <N, T> const& a) noexcept
{
        using std::atan;
        auto const
    denominator = 1 + a.value * a.value;
    return dual_t {
          atan (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / denominator; }
          )
    };
}
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
atan2 (A const& a, B const& b) noexcept
{
        using std::atan2;
        using
    result_t = decltype (atan2 (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    y = detail::convert <result_t> (a);
        auto const
    x = detail::convert <result_t> (b);
        auto const
    y_value = detail::value_of (y);
        auto const
    x_value = detail::value_of (x);
        auto const
    tmp = x_value * x_value + y_value * y_value;
    return dual_t <n, result_t> {
          atan2 (y_value, x_value)
        , detail::combine_terms <result_t, n> (
              detail::term (
                    x
                  , [&] (auto const& d) { return -d * y_value / tmp; }
              )
            , detail::term (
                  y
                , [&] (auto const& d) { return d * x_value / tmp; }
              )
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
cos (dual_t <N, T> const& a) noexcept
{
        using std::cos, std::sin;
        auto const
    sine = sin (a.value);
    return dual_t {
          cos (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return -d * sine; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
sin (dual_t <N, T> const& a) noexcept
{
        using std::sin, std::cos;
        auto const
    cosine = cos (a.value);
    return dual_t {
          sin (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * cosine; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
tan (dual_t <N, T> const& a) noexcept
{
        using std::tan;
        auto const
    tmp = tan (a.value);
        auto const
    factor = 1 + tmp * tmp;
    return dual_t {
          tmp
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * factor; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
acosh (dual_t <N, T> const& a) noexcept
{
        using std::acosh, std::sqrt;
    // (x - 1) (x + 1) rather than x^2 - 1, which cancels near x = 1.
        auto const
    root = sqrt ((a.value - 1) * (a.value + 1));
    return dual_t {
          acosh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / root; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
asinh (dual_t <N, T> const& a) noexcept
{
        using std::asinh, std::sqrt;
        auto const
    root = sqrt (1 + a.value * a.value);
    return dual_t {
          asinh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / root; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
atanh (dual_t <N, T> const& a) noexcept
{
        using std::atanh;
    // (1 - x) (1 + x) rather than 1 - x^2, which cancels near |x| = 1.
        auto const
    denominator = (1 - a.value) * (1 + a.value);
    return dual_t {
          atanh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / denominator; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
cosh (dual_t <N, T> const& a) noexcept
{
        using std::cosh, std::sinh;
        auto const
    hyperbolic_sine = sinh (a.value);
    return dual_t {
          cosh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * hyperbolic_sine; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
sinh (dual_t <N, T> const& a) noexcept
{
        using std::sinh, std::cosh;
        auto const
    hyperbolic_cosine = cosh (a.value);
    return dual_t {
          sinh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * hyperbolic_cosine; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
tanh (dual_t <N, T> const& a) noexcept
{
        using std::tanh, std::cosh;
    // 1 / cosh^2 rather than 1 - tanh^2, which cancels for large |x|, and
    // squaring 1 / cosh rather than cosh, which would overflow first.
        auto const
    tmp = 1 / cosh (a.value);
    return dual_t {
          tanh (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * tmp * tmp; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
exp (dual_t <N, T> const& a) noexcept
{
        using std::exp;
        auto const
    tmp = exp (a.value);
    return dual_t {
          tmp
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * tmp; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
exp2 (dual_t <N, T> const& a) noexcept
{
        using std::exp2;
        auto const
    tmp = exp2 (a.value);
        auto const
    ln2 = std::numbers::ln2_v <detail::floating_point_type_t <T>>;
    return dual_t {
          tmp
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * tmp * ln2; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
expm1 (dual_t <N, T> const& a) noexcept
{
        using std::expm1, std::exp;
        auto const
    exponential = exp (a.value);
    return dual_t {
          expm1 (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * exponential; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
log (dual_t <N, T> const& a) noexcept
{
        using std::log;
    return dual_t {
          log (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / a.value; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
log10 (dual_t <N, T> const& a) noexcept
{
        using std::log10;
        auto const
    ln10 = std::numbers::ln10_v <detail::floating_point_type_t <T>>;
    return dual_t {
          log10 (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / a.value / ln10; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
log1p (dual_t <N, T> const& a) noexcept
{
        using std::log1p;
        auto const
    denominator = a.value + 1;
    return dual_t {
          log1p (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / denominator; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
log2 (dual_t <N, T> const& a) noexcept
{
        using std::log2;
        auto const
    ln2 = std::numbers::ln2_v <detail::floating_point_type_t <T>>;
    return dual_t {
          log2 (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / a.value / ln2; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
cbrt (dual_t <N, T> const& a) noexcept
{
        using std::cbrt;
        auto const
    tmp = cbrt (a.value);
        auto const
    denominator = 3 * tmp * tmp;
    return dual_t {
          tmp
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / denominator; }
          )
    };
}
// abs and fabs have no derivative at 0: it is taken as that of the sign of
// the zero, copysign (1, x), +1 at +0 and -1 at -0, consistently with the
// signed zeros, and so that the derivative of abs (x) at x = 0 is the limit
// on the side of the sign of the zero.
    template <std::size_t N, class T>
    constexpr auto
abs (dual_t <N, T> const& a) noexcept
{
        using std::abs, std::copysign;
        auto const
    sign = copysign (
          detail::floating_point_type_t <T> { 1 }
        , detail::floating_point_value (a.value)
    );
    return dual_t {
          abs (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * sign; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
fabs (dual_t <N, T> const& a) noexcept
{
        using std::fabs, std::copysign;
        auto const
    sign = copysign (
          detail::floating_point_type_t <T> { 1 }
        , detail::floating_point_value (a.value)
    );
    return dual_t {
          fabs (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * sign; }
          )
    };
}
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
hypot (A const& a, B const& b) noexcept
{
        using std::hypot;
        using
    result_t = decltype (hypot (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    x_value = detail::value_of (x);
        auto const
    y_value = detail::value_of (y);
        auto const
    tmp = hypot (x_value, y_value);
    return dual_t <n, result_t> {
          tmp
        , detail::combine_terms <result_t, n> (
              detail::term (
                    x
                  , [&] (auto const& d) { return d * x_value / tmp; }
              )
            , detail::term (
                  y
                , [&] (auto const& d) { return d * y_value / tmp; }
              )
          )
    };
}
    template <class A, class B, class C>
    requires detail::dual_arguments <A, B, C>
    constexpr auto
hypot (A const& a, B const& b, C const& c) noexcept
{
        using std::hypot;
        using
    result_t = decltype (
        hypot (detail::value_of (a), detail::value_of (b), detail::value_of (c))
    );
        constexpr auto
    n = detail::common_differentials_count <A, B, C>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    z = detail::convert <result_t> (c);
        auto const
    x_value = detail::value_of (x);
        auto const
    y_value = detail::value_of (y);
        auto const
    z_value = detail::value_of (z);
        auto const
    tmp = hypot (x_value, y_value, z_value);
    return dual_t <n, result_t> {
          tmp
        , detail::combine_terms <result_t, n> (
              detail::term (
                    x
                  , [&] (auto const& d) { return d * x_value / tmp; }
              )
            , detail::term (
                  y
                , [&] (auto const& d) { return d * y_value / tmp; }
              )
            , detail::term (
                  z
                , [&] (auto const& d) { return d * z_value / tmp; }
              )
          )
    };
}
// d pow (a, b) = b pow (a, b - 1) da + pow (a, b) log (a) db. A term whose
// differential is zero contributes zero, even where its factor is infinite or
// NaN (log (a) for a <= 0, pow (a, b - 1) for a = 0 and b < 1): a constant
// exponent or base gives the same result as a scalar one, e.g. the derivative
// of pow (x, 2) is -4 at x = -2, and -0 at x = -0. The factors are also taken
// as zero where the mathematical derivative is: b pow (a, b - 1) for b = 0
// (pow (a, 0) is constant), and pow (a, b) log (a) where pow (a, b) is zero
// and a is not negative (a = 0 and b > 0, a = +inf and b < 0: pow (a, b) is
// zero around b). Elsewhere, they follow the mathematics, e.g. d/db pow (a, b)
// is NaN for a < 0, where pow (a, b) is not real around b, even where
// pow (a, b) underflows to zero, and -inf at a = b = 0.
    namespace
detail
{
    // The tests for zero are exact, and at each level of a nested dual: a
    // dual whose value is zero but not its differentials is not a constant.
        template <class Result, class T, class U>
        constexpr Result
    pow_partial_base (T const& a, U const& b) noexcept
    {
            using std::pow;
        if (is_exactly_zero (b))
        {
            return {};
        }
        return b * pow (a, b - 1);
    }

        template <class T, class P>
        constexpr P
    pow_partial_exponent (T const& a, P const& p) noexcept
    {
            using std::log;
        if (is_exactly_zero (p) and a >= 0)
        {
            return {};
        }
        return p * log (a);
    }
} // namespace detail

    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
pow (A const& a, B const& b) noexcept
{
        using std::pow;
        using
    result_t = decltype (pow (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    x_value = detail::value_of (x);
        auto const
    y_value = detail::value_of (y);
        auto const
    p = pow (x_value, y_value);
    // The partial derivatives, only for the arguments that are duals.
        auto const
    partial_x = [&]
    {
        if constexpr (is_dual_v <A>)
        {
            return detail::pow_partial_base <result_t> (x_value, y_value);
        }
        else
        {
            return result_t {};
        }
    } ();
        auto const
    partial_y = [&]
    {
        if constexpr (is_dual_v <B>)
        {
            return detail::pow_partial_exponent (x_value, p);
        }
        else
        {
            return result_t {};
        }
    } ();
    return dual_t <n, result_t> {
          p
        , detail::combine_terms <result_t, n> (
              detail::term (x, [&] (auto const& d) { return d * partial_x; })
            , detail::term (y, [&] (auto const& d) { return d * partial_y; })
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
sqrt (dual_t <N, T> const& a) noexcept
{
        using std::sqrt;
        auto const
    tmp = sqrt (a.value);
        auto const
    denominator = 2 * tmp;
    return dual_t {
          tmp
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d / denominator; }
          )
    };
}

// The functions of <cmath> with a derivative, in its order, after those above.

    namespace
detail
{
    // exp (-x^2), accurately: x^2 rounded would make an error of x^2 times
    // its rounding, so it is split exactly into h + l, with
    // exp (-x^2) = exp (-h) exp (-l) = exp (-h) (1 - l), as l is less than
    // the rounding of h. At each level of a nested dual.
        template <class T>
        constexpr T
    exp_minus_square (T const& x) noexcept
    {
        if constexpr (is_dual_v <T>)
        {
                auto const
            e = exp_minus_square (x.value);
            return T {
                  e
                , transform_differentials (
                      x.differentials
                    , [&] (auto const& d) { return -2 * x.value * e * d; }
                  )
            };
        }
        else
        {
                using std::exp, std::fma;
                auto const
            h = x * x;
                auto const
            l = fma (x, x, -h);
            return exp (-h) * (1 - l);
        }
    }
} // namespace detail

    template <std::size_t N, class T>
    constexpr auto
erf (dual_t <N, T> const& a) noexcept
{
        using std::erf;
        auto const
    factor = 2 * std::numbers::inv_sqrtpi_v <detail::floating_point_type_t <T>>
        * detail::exp_minus_square (a.value);
    return dual_t {
          erf (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return d * factor; }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
erfc (dual_t <N, T> const& a) noexcept
{
        using std::erfc;
        auto const
    factor = 2 * std::numbers::inv_sqrtpi_v <detail::floating_point_type_t <T>>
        * detail::exp_minus_square (a.value);
    return dual_t {
          erfc (a.value)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return -d * factor; }
          )
    };
}

// The mantissa x 2^-e, whose derivative is 2^-e, with e stored in exponent.
    template <std::size_t N, class T>
    constexpr auto
frexp (dual_t <N, T> const& a, int* exponent) noexcept
{
        using std::frexp, std::ldexp;
        auto const
    mantissa = frexp (a.value, exponent);
        auto const
    e = *exponent;
    return dual_t {
          mantissa
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return ldexp (d, -e); }
          )
    };
}
// x 2^n, whose derivative is 2^n: computed exactly, as the value.
    template <std::size_t N, class T>
    constexpr auto
ldexp (dual_t <N, T> const& a, int exponent) noexcept
{
        using std::ldexp;
    return dual_t {
          ldexp (a.value, exponent)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return ldexp (d, exponent); }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
scalbn (dual_t <N, T> const& a, int exponent) noexcept
{
        using std::scalbn;
    return dual_t {
          scalbn (a.value, exponent)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return scalbn (d, exponent); }
          )
    };
}
    template <std::size_t N, class T>
    constexpr auto
scalbln (dual_t <N, T> const& a, long exponent) noexcept
{
        using std::scalbln;
    return dual_t {
          scalbln (a.value, exponent)
        , detail::transform_differentials (
              a.differentials
            , [&] (auto const& d) { return scalbln (d, exponent); }
          )
    };
}
// The fractional part, whose derivative is 1, with the integral part, a
// constant, stored in integral_part.
    template <std::size_t N, class T>
    constexpr auto
modf (dual_t <N, T> const& a, dual_t <N, T>* integral_part) noexcept
{
        using std::modf;
        auto
    integral = T {};
        auto const
    fractional = modf (a.value, &integral);
    *integral_part = dual_t <N, T> { integral };
    return dual_t <N, T> { fractional, a.differentials };
}

// fmod, remainder and remquo: x - n y, with n the quotient x / y rounded
// toward zero (fmod) or to the nearest (remainder, remquo), constant between
// the jumps: the derivative is dx - n dy.
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
fmod (A const& a, B const& b) noexcept
{
        using std::fmod;
        using
    result_t = decltype (fmod (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    r = fmod (detail::value_of (x), detail::value_of (y));
        auto const
    integer_quotient = detail::quotient (x, y, r);
    return dual_t <n, result_t> {
          r
        , detail::combine_terms <result_t, n> (
              detail::term (x, [] (auto const& d) { return d; })
            , detail::term (
                  y
                , [&] (auto const& d) { return -d * integer_quotient; }
              )
          )
    };
}
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
remainder (A const& a, B const& b) noexcept
{
        using std::remainder;
        using
    result_t = decltype (
        remainder (detail::value_of (a), detail::value_of (b))
    );
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    r = remainder (detail::value_of (x), detail::value_of (y));
        auto const
    integer_quotient = detail::quotient (x, y, r);
    return dual_t <n, result_t> {
          r
        , detail::combine_terms <result_t, n> (
              detail::term (x, [] (auto const& d) { return d; })
            , detail::term (
                  y
                , [&] (auto const& d) { return -d * integer_quotient; }
              )
          )
    };
}
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
remquo (A const& a, B const& b, int* quotient) noexcept
{
        using std::remquo;
        using
    result_t = decltype (
        remquo (detail::value_of (a), detail::value_of (b), quotient)
    );
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    r = remquo (detail::value_of (x), detail::value_of (y), quotient);
        auto const
    integer_quotient = detail::quotient (x, y, r);
    return dual_t <n, result_t> {
          r
        , detail::combine_terms <result_t, n> (
              detail::term (x, [] (auto const& d) { return d; })
            , detail::term (
                  y
                , [&] (auto const& d) { return -d * integer_quotient; }
              )
          )
    };
}

// The magnitude of x with the sign of y: the derivative with respect to x is
// the product of their signs, and that with respect to y is zero.
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
copysign (A const& a, B const& b) noexcept
{
        using std::copysign;
        using
    result_t = decltype (copysign (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        using
    floating_point_t = detail::floating_point_type_t <result_t>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    x_value = detail::floating_point_value (detail::value_of (x));
        auto const
    y_value = detail::floating_point_value (detail::value_of (y));
        auto const
    sign = copysign (floating_point_t { 1 }, x_value)
         * copysign (floating_point_t { 1 }, y_value);
    return dual_t <n, result_t> {
          copysign (detail::value_of (x), detail::value_of (y))
        , detail::combine_terms <result_t, n> (
              detail::term (x, [&] (auto const& d) { return d * sign; })
          )
    };
}

// The positive difference, max (x - y, 0): the derivative is that of x - y
// where x > y, and zero elsewhere, including where x = y, and where x or y is
// NaN.
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
fdim (A const& a, B const& b) noexcept
{
        using std::fdim;
        using
    result_t = decltype (fdim (detail::value_of (a), detail::value_of (b)));
        constexpr auto
    n = detail::common_differentials_count <A, B>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto
    r = dual_t <n, result_t> {
        fdim (detail::value_of (x), detail::value_of (y))
    };
    if (detail::value_of (x) > detail::value_of (y))
    {
        r.differentials = detail::combine_terms <result_t, n> (
              detail::term (x, [] (auto const& d) { return d; })
            , detail::term (y, [] (auto const& d) { return -d; })
        );
    }
    return r;
}

// fmax and fmin: the derivative is that of the argument selected, the first
// one where they are equal, and the one that isn't NaN where one is, as for
// the value.
    namespace
detail
{
        template <bool Maximum, class A, class B>
        constexpr auto
    select (A const& a, B const& b) noexcept
    {
            using std::fmax, std::fmin, std::isnan;
            using
        result_t = decltype (fmax (value_of (a), value_of (b)));
            constexpr auto
        n = common_differentials_count <A, B>;
            auto const
        x = convert <result_t> (a);
            auto const
        y = convert <result_t> (b);
            auto const
        x_value = floating_point_value (value_of (x));
            auto const
        y_value = floating_point_value (value_of (y));
            auto const
        x_selected = Maximum ? x_value >= y_value : x_value <= y_value;
            auto const
        first = isnan (y_value) or (not isnan (x_value) and x_selected);
            auto
        r = dual_t <n, result_t> {
            Maximum
                ? fmax (value_of (x), value_of (y))
                : fmin (value_of (x), value_of (y))
        };
            auto const
        identity = [] (auto const& d) { return d; };
        r.differentials = first
            ? combine_terms <result_t, n> (term (x, identity))
            : combine_terms <result_t, n> (term (y, identity));
        return r;
    }
} // namespace detail

    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
fmax (A const& a, B const& b) noexcept
{
    return detail::select <true> (a, b);
}
    template <class A, class B>
    requires detail::dual_arguments <A, B>
    constexpr auto
fmin (A const& a, B const& b) noexcept
{
    return detail::select <false> (a, b);
}

// x y + z, with a single rounding of the value: the derivative is
// y dx + x dy + dz.
    template <class A, class B, class C>
    requires detail::dual_arguments <A, B, C>
    constexpr auto
fma (A const& a, B const& b, C const& c) noexcept
{
        using std::fma;
        using
    result_t = decltype (
        fma (detail::value_of (a), detail::value_of (b), detail::value_of (c))
    );
        constexpr auto
    n = detail::common_differentials_count <A, B, C>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    z = detail::convert <result_t> (c);
    return dual_t <n, result_t> {
          fma (detail::value_of (x), detail::value_of (y), detail::value_of (z))
        , detail::combine_terms <result_t, n> (
              detail::term (
                    x
                  , [&] (auto const& d) { return d * detail::value_of (y); }
              )
            , detail::term (
                  y
                , [&] (auto const& d) { return d * detail::value_of (x); }
              )
            , detail::term (z, [] (auto const& d) { return d; })
          )
    };
}

// The linear interpolation a + t (b - a), with the properties of std::lerp
// for the value: the derivative is (1 - t) da + t db + (b - a) dt.
    template <class A, class B, class C>
    requires detail::dual_arguments <A, B, C>
    constexpr auto
lerp (A const& a, B const& b, C const& c) noexcept
{
        using std::lerp;
        using
    result_t = decltype (
        lerp (detail::value_of (a), detail::value_of (b), detail::value_of (c))
    );
        constexpr auto
    n = detail::common_differentials_count <A, B, C>;
        auto const
    x = detail::convert <result_t> (a);
        auto const
    y = detail::convert <result_t> (b);
        auto const
    t = detail::convert <result_t> (c);
        auto const
    t_value = detail::value_of (t);
        auto const
    difference = detail::value_of (y) - detail::value_of (x);
    return dual_t <n, result_t> {
          lerp (detail::value_of (x), detail::value_of (y), t_value)
        , detail::combine_terms <result_t, n> (
              detail::term (
                    x
                  , [&] (auto const& d) { return d * (1 - t_value); }
              )
            , detail::term (y, [&] (auto const& d) { return d * t_value; })
            , detail::term (
                  t
                , [&] (auto const& d) { return d * difference; }
              )
          )
    };
}

// The functions constant between their jumps: a dual with zero
// differentials, also at the jumps, so that they compose with the others,
// or, for those whose result is an integer, the integer.
    template <std::size_t N, class T>
    constexpr auto
ilogb (dual_t <N, T> const& a) noexcept
{
        using std::ilogb;
    return ilogb (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
logb (dual_t <N, T> const& a) noexcept
{
        using std::logb;
    return dual_t <N, T> { logb (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
ceil (dual_t <N, T> const& a) noexcept
{
        using std::ceil;
    return dual_t <N, T> { ceil (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
floor (dual_t <N, T> const& a) noexcept
{
        using std::floor;
    return dual_t <N, T> { floor (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
nearbyint (dual_t <N, T> const& a) noexcept
{
        using std::nearbyint;
    return dual_t <N, T> { nearbyint (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
rint (dual_t <N, T> const& a) noexcept
{
        using std::rint;
    return dual_t <N, T> { rint (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
lrint (dual_t <N, T> const& a) noexcept
{
        using std::lrint;
    return lrint (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
llrint (dual_t <N, T> const& a) noexcept
{
        using std::llrint;
    return llrint (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
round (dual_t <N, T> const& a) noexcept
{
        using std::round;
    return dual_t <N, T> { round (a.value) };
}
    template <std::size_t N, class T>
    constexpr auto
lround (dual_t <N, T> const& a) noexcept
{
        using std::lround;
    return lround (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
llround (dual_t <N, T> const& a) noexcept
{
        using std::llround;
    return llround (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
trunc (dual_t <N, T> const& a) noexcept
{
        using std::trunc;
    return dual_t <N, T> { trunc (a.value) };
}

// Classification and comparison: of the values, like the comparison
// operators, whatever the differentials.
    template <std::size_t N, class T>
    constexpr auto
fpclassify (dual_t <N, T> const& a) noexcept
{
        using std::fpclassify;
    return fpclassify (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
isfinite (dual_t <N, T> const& a) noexcept
{
        using std::isfinite;
    return isfinite (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
isinf (dual_t <N, T> const& a) noexcept
{
        using std::isinf;
    return isinf (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
isnan (dual_t <N, T> const& a) noexcept
{
        using std::isnan;
    return isnan (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
isnormal (dual_t <N, T> const& a) noexcept
{
        using std::isnormal;
    return isnormal (a.value);
}
    template <std::size_t N, class T>
    constexpr auto
signbit (dual_t <N, T> const& a) noexcept
{
        using std::signbit;
    return signbit (a.value);
}

// The comparison functions are overloads for each combination of duals and
// numbers, rather than templates of any two arguments like the functions of
// two arguments above: the C runtime of Microsoft (UCRT) declares them as
// templates of any two arguments, with which those would be ambiguous.
#define CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(f)  \
    template <std::size_t N, class T, class U>              \
    requires detail::same_structure <T, U>                  \
    constexpr bool                                          \
f (dual_t <N, T> const& a, dual_t <N, U> const& b) noexcept \
{                                                           \
        using std::f;                                       \
    return f (a.value, b.value);                            \
}                                                           \
    template <std::size_t N, class T, detail::arithmetic U> \
    constexpr bool                                          \
f (dual_t <N, T> const& a, U const& b) noexcept             \
{                                                           \
        using std::f;                                       \
    return f (a.value, b);                                  \
}                                                           \
    template <std::size_t N, class T, detail::arithmetic U> \
    constexpr bool                                          \
f (U const& a, dual_t <N, T> const& b) noexcept             \
{                                                           \
        using std::f;                                       \
    return f (a, b.value);                                  \
}
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(isgreater)
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(isgreaterequal)
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(isless)
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(islessequal)
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(islessgreater)
CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON(isunordered)
#undef CALCULISTO_AUTOMATIC_DIFFERENTIATION_COMPARISON
} // namespace calculisto::automatic_differentiation

// The limits of a dual are those of its value: its static members are
// theirs, and its functions give the constants of their values, with zero
// differentials (e.g. epsilon (), quiet_NaN ()). For a dual of duals, those
// of the duals of its value, down to the floating-point type.
    template <std::size_t N, class T>
    struct
std::numeric_limits <calculisto::automatic_differentiation::dual_t <N, T>>
{
        static constexpr bool
    is_specialized = true;
        static constexpr int
    digits = std::numeric_limits <T>::digits;
        static constexpr int
    digits10 = std::numeric_limits <T>::digits10;
        static constexpr int
    max_digits10 = std::numeric_limits <T>::max_digits10;
        static constexpr bool
    is_signed = std::numeric_limits <T>::is_signed;
        static constexpr bool
    is_integer = std::numeric_limits <T>::is_integer;
        static constexpr bool
    is_exact = std::numeric_limits <T>::is_exact;
        static constexpr int
    radix = std::numeric_limits <T>::radix;
        static constexpr int
    min_exponent = std::numeric_limits <T>::min_exponent;
        static constexpr int
    min_exponent10 = std::numeric_limits <T>::min_exponent10;
        static constexpr int
    max_exponent = std::numeric_limits <T>::max_exponent;
        static constexpr int
    max_exponent10 = std::numeric_limits <T>::max_exponent10;
        static constexpr bool
    has_infinity = std::numeric_limits <T>::has_infinity;
        static constexpr bool
    has_quiet_NaN = std::numeric_limits <T>::has_quiet_NaN;
        static constexpr bool
    has_signaling_NaN = std::numeric_limits <T>::has_signaling_NaN;
    // Deprecated in C++23, as those of the standard: reading the value's
    // ones warns with some standard libraries (clang-cl defines __clang__,
    // not __GNUC__).
#if defined (__GNUC__) or defined (__clang__)
#   pragma GCC diagnostic push
#   pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#elif defined (_MSC_VER)
#   pragma warning (push)
#   pragma warning (disable: 4996)
#endif
#if __cplusplus > 202002L
        [[deprecated]]
#endif
        static constexpr std::float_denorm_style
    has_denorm = std::numeric_limits <T>::has_denorm;
#if __cplusplus > 202002L
        [[deprecated]]
#endif
        static constexpr bool
    has_denorm_loss = std::numeric_limits <T>::has_denorm_loss;
#if defined (__GNUC__) or defined (__clang__)
#   pragma GCC diagnostic pop
#elif defined (_MSC_VER)
#   pragma warning (pop)
#endif
        static constexpr bool
    is_iec559 = std::numeric_limits <T>::is_iec559;
        static constexpr bool
    is_bounded = std::numeric_limits <T>::is_bounded;
        static constexpr bool
    is_modulo = std::numeric_limits <T>::is_modulo;
        static constexpr bool
    traps = std::numeric_limits <T>::traps;
        static constexpr bool
    tinyness_before = std::numeric_limits <T>::tinyness_before;
        static constexpr std::float_round_style
    round_style = std::numeric_limits <T>::round_style;

        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    min () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::min ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    max () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::max ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    lowest () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::lowest ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    epsilon () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::epsilon ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    round_error () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::round_error ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    infinity () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::infinity ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    quiet_NaN () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::quiet_NaN ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    signaling_NaN () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::signaling_NaN ()
        };
    }
        static constexpr calculisto::automatic_differentiation::dual_t <N, T>
    denorm_min () noexcept
    {
        return calculisto::automatic_differentiation::dual_t <N, T> {
            std::numeric_limits <T>::denorm_min ()
        };
    }
};
