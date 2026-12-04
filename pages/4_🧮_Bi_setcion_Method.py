import math
import pandas as pd
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

x = sp.symbols("x")

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)



def build_function(text):
    text = text.strip()

    if text == "":
        raise ValueError("The equation is empty. Type an equation first (example: x^3 - x - 11).")

    if text.count("=") > 1:
        raise ValueError("There is more than one '=' sign. Use only one.")


    if "=" in text:
        left, right = text.split("=")
        if left.strip() == "" or right.strip() == "":
            raise ValueError("The equation is incomplete. There must be something on both sides of '='.")
        text = f"({left}) - ({right})"

    try:
        expr = parse_expr(text, local_dict={"x": x, "e": sp.E}, transformations=TRANSFORMS)
    except Exception:
        raise ValueError(
            "The equation is written incorrectly and I can't understand it. "
            "Valid examples: x^3 - x - 11  or  2*x - cos(x)  or  exp(x) - 3"
        ) from None

    if not isinstance(expr, sp.Expr):
        raise ValueError("Enter an equation in x only, without signs like > or <.")

    other_symbols = expr.free_symbols - {x}
    if other_symbols:
        names = ", ".join(sorted(str(s) for s in other_symbols))
        raise ValueError(f"The equation contains symbols other than x: ({names}). Only x is allowed.")

    if x not in expr.free_symbols:
        raise ValueError("The equation has no x. Write an equation in terms of x.")

    f = sp.lambdify(x, expr, modules=["math"])
    return f, expr



def f_value(f, value):
    try:
        result = f(value)
    except Exception:
        raise ValueError(
            f"Can't evaluate the equation at x = {value:g}. "
            "It may involve division by zero, or a square root / logarithm of a negative number."
        ) from None

    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError(f"The value of the equation at x = {value:g} is not a real number. Try other values.")

    return float(result)



def bisection(f, xl, xu, tol, max_iter):
    rows = []
    xr_old = 0.0
    

    for i in range(1, max_iter + 1):
        xr = (xl + xu) / 2
        f_xr = f_value(f, xr)
        test = f_value(f, xl) * f_xr  # test function

        if i == 1:
            ea = float("nan")
        elif xr == 0:
            ea = 0.0
        else:
            ea = abs((xr - xr_old) / xr) * 100

        rows.append(
            {
                "Iteration": i,
                "xl": xl,
                "xu": xu,
                "xr": xr,
                "f(xr)": f_xr,
                "f(xl)*f(xr)": test,
                "Ea %": ea,
            }
        )

        if test == 0:
            break

        if test < 0:
            xu = xr
        else:
            xl = xr

        if i > 1 and ea <= tol:
            break

        xr_old = xr

    df = pd.DataFrame(rows).set_index("Iteration")
    return df



st.set_page_config(page_title="Bisection Method", page_icon="🧮")
st.title("🧮 Bisection Method")
st.caption("Find a root of an equation using the bisection method")

equation_text = st.text_input("Equation f(x)", placeholder ="x^3 - x - 11")

col1, col2 = st.columns(2)
a = col1.number_input("First value", step=0.5, format="%.4f")
b = col2.number_input("Second value", step=0.5, format="%.4f")

col3, col4 = st.columns(2)
tol = col3.number_input("Tolerance (%)", min_value=0.0005, step=0.0001, format="%.4f")
max_iter = col4.number_input("Max iterations",value = 5 , min_value=1, max_value=200, step=1)

if st.button("Sovle" , type= 'primary') : 
    st.session_state["Solved"] = True

if st.session_state.get('Solved'):
    try:
        f, expr = build_function(equation_text)
        st.latex("f(x) = " + sp.latex(expr))

        xl, xu = float(a), float(b)

        if xl == xu:
            raise ValueError("The two values are equal! There must be a difference between them to form an interval.")

        if xl > xu:
            xl, xu = xu, xl
            st.info(f"The smaller value was entered second, so I reordered them: xl = {xl:g} and xu = {xu:g}")

        f_xl = f_value(f, xl)
        f_xu = f_value(f, xu)

        if f_xl == 0:
            st.success(f"xl = {xl:g} is the root itself (f(xl) = 0)")
            st.stop()
        if f_xu == 0:
            st.success(f"xu = {xu:g} is the root itself (f(xu) = 0)")
            st.stop()

        if f_xl * f_xu > 0:
            raise ValueError(
                f"f(xl) × f(xu) = {f_xl * f_xu:.4g}, which is greater than zero \n\n"
                f"f({xl:g}) = {f_xl:.4g} and f({xu:g}) = {f_xu:.4g} (same sign), "
                "so a root between these two values is not guaranteed. Try other values."
            )

    except ValueError as err:
        st.error(str(err))
        st.stop()



    try:
        df = bisection(f, xl, xu, tol, int(max_iter))
    except ValueError as err:
        st.error(str(err))
        st.stop()

    choice = st.selectbox(
        "Choose the root:",
        ["Best root", "I'll pick the iteration"],
    )

    if choice == "Best root":
        chosen_iter = df["Ea %"].abs().idxmin()
    else:
        chosen_iter = st.number_input(
            "Iteration number", min_value=1, max_value=len(df), value=len(df), step=1
        )

    root = df.loc[chosen_iter, "xr"]
    f_root = df.loc[chosen_iter, "f(xr)"]
    st.success(f"Root = {root:.8f}   (iteration {chosen_iter})   |   f(root) = {f_root:.3e}")



    def highlight_chosen(row):
        color = "background-color: #c8e6c9; color: black" if row.name == chosen_iter else ""
        return [color] * len(row)


    styled = df.style.apply(highlight_chosen, axis=1).format(
        {
            "xl": "{:.6f}",
            "xu": "{:.6f}",
            "xr": "{:.6f}",
            "f(xr)": "{:.6f}",
            "f(xl)*f(xr)": "{:.4g}",
            "Ea %": "{:.4f}",
        },
        na_rep="-",
        )
    st.dataframe(styled)
