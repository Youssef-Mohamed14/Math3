import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st 

st.set_page_config(page_title="Linear Regression", page_icon="📈", layout="centered")
st.title("📈 Linear Regression (Least Squares)")
st.caption("Enter X and Y values separated by spaces or commas (e.g. 1 2 3 4 or 1, 2, 3, 4)")


def parse_numbers(text: str):
    """Convert a string like '1 2, 3' to a list of floats."""
    parts = [p for p in re.split(r"[,\s;]+", text.strip()) if p]
    return [float(p) for p in parts]


# ---------- Inputs ----------
col1, col2 = st.columns(2)
x_text = col1.text_input("X values", placeholder="1 2 3 4 5")
y_text = col2.text_input("Y values", placeholder="2 4 5 4 5")

if st.button("Solve", type="primary"):
    st.session_state["solved"] = True

# ---------- Solve ----------
if st.session_state.get("solved"):
    try:
        x = np.array(parse_numbers(x_text))
        y = np.array(parse_numbers(y_text))
    except ValueError:
        st.error("Please enter valid numbers only.")
        st.stop()

    if len(x) != len(y):
        st.error(f"The number of X values ({len(x)}) must equal the number of Y values ({len(y)}).")
        st.stop()
    if len(x) < 2:
        st.error("At least two data points are required.")
        st.stop()

    df = pd.DataFrame({"X": x, "Y": y})
    df["X^2"] = df["X"] ** 2
    df["X*Y"] = df["X"] * df["Y"]

    total = df.sum()
    n = df["X"].count()

    denom = n * total["X^2"] - total["X"] ** 2
    if denom == 0:
        st.error("All X values are identical, so a regression line cannot be computed.")
        st.stop()

    a1 = (n * total["X*Y"] - total["X"] * total["Y"]) / denom
    a0 = df["Y"].mean() - a1 * df["X"].mean()

    df["Y_pred"] = a0 + a1 * df["X"]
    df["Error"] = df["Y"] - df["Y_pred"]

    # ---------- Table ----------
    st.subheader("Table")
    st.dataframe(df, use_container_width=True)

    st.write("**Sums (Σ):**")
    st.dataframe(total.to_frame("Total").T[["X", "Y", "X^2", "X*Y"]], use_container_width=True)

    # ---------- Coefficients & equation ----------
    st.subheader("Result")
    c1, c2 = st.columns(2)
    c1.metric("a0 (Intercept)", f"{a0:.4f}")
    c2.metric("a1 (Slope)", f"{a1:.4f}")
    st.success(f"Final equation:  y = {a0:.4f} + {a1:.4f} x")

    # ---------- Optional test ----------
    st.subheader("Test (optional)")
    do_test = st.checkbox("Test the model on a custom X value")
    x_test = y_test = None
    if do_test:
        x_test = st.number_input("X value to test", value=0.00)
        y_test = a0 + a1 * x_test
        st.info(f"y_test = {y_test:.2f}  (at x = {x_test:g})")
    
    # ---------- Plot ----------
    st.subheader("Graph")
    plt.style.use("ggplot")
    fig, ax = plt.subplots()
    ax.scatter(df["X"], df["Y"], c="b", label="Data")
    ax.plot(df["X"], df["Y_pred"], c="r", label="Regression line")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    st.pyplot(fig)


