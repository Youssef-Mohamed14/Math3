import numpy as np
import pandas as pd
import streamlit as st


def check_diagonal_dominance(A: np.ndarray):
    diag = np.abs(np.diag(A))
    off_diag = np.abs(A).sum(axis=1) - diag
    bad_rows = [i + 1 for i in range(len(diag)) if diag[i] <= off_diag[i]]
    return len(bad_rows) == 0, bad_rows

def gauss_jacobi(A, b, x0, max_iter, tol):
    n = len(b)
    D = np.diag(A)
    x = x0.astype(float).copy()

    rows = [[0, *x, *([np.nan] * n), np.nan]]
    converged = False

    for k in range(1, max_iter + 1):
            x_new = (b - (A @ x - D * x)) / D

            with np.errstate(divide="ignore", invalid="ignore"):
                Ea = np.abs((x_new - x) / x_new)
            # avoid 0/0 -> NaN when x_new == 0
            Ea = np.where(x_new == 0, np.where(x == 0, 0.0, np.inf), Ea)

            rows.append([k, *x_new, *Ea, Ea.max()])
            x = x_new

            if Ea.max() < tol:
                converged = True
                break

    columns = (
        ["Iteration"]
        + [f"X{i + 1}" for i in range(n)]
        + [f"Ea{i + 1}" for i in range(n)]
        + ["Max Ea"]
    )
    return pd.DataFrame(rows, columns=columns), converged


# ================== Seidel =================================
def gauss_seidel(A, b, x0, max_iter=7, tol=.0005):
    n = len(b)
    D = np.diag(A)
    x = x0.astype(float).copy()

    rows = [[0, *x, *([np.nan] * n), np.nan]]
    converged = False

    for k in range(1, max_iter + 1):
        x_old = x.copy()  

        for i in range(n):
            row_sum = np.dot(A[i], x) - D[i] * x[i]
            x[i] = (b[i] - row_sum) / D[i]

        with np.errstate(divide="ignore", invalid="ignore"):
            Ea = np.abs((x - x_old) / x)

        # avoid 0/0 -> NaN when x == 0
        Ea = np.where(x == 0, np.where(x_old == 0, 0.0, np.inf), Ea)

        rows.append([k, *x, *Ea, Ea.max()])

        if Ea.max() < tol:
            converged = True
            break

    columns = (
            ["Iteration"]
            + [f"X{i + 1}" for i in range(n)]
            + [f"Ea{i + 1}" for i in range(n)]
            + ["Max Ea"]
        )
    return pd.DataFrame(rows, columns=columns), converged



# ================= GUI =============================
st.set_page_config(page_title="Jacobi and Seidal", layout="wide")
st.title("Guess (Jacobi and Seidal) Methods", text_alignment='center' )

n = int(st.number_input("Number of variables (n)", min_value=2, max_value=10, value=3, step=1))

var_names = [f"X{i + 1}" for i in range(n)]
eq_names = [f"Eq{i + 1}" for i in range(n)]

# default example (diagonally dominant)
if n == 3:
    default_A = np.array([[10.0, -1.0, 2.0], [-1.0, 11.0, -1.0], [2.0, -1.0, 10.0]])
    default_b = np.array([6.0, 25.0, -11.0])
else:
    default_A = np.ones((n, n)) + np.eye(n) * (2 * n)
    default_b = np.arange(1, n + 1, dtype=float)

c1, c2, c3 = st.columns([n + 1, 1, 1])
with c1:
    st.subheader("Matrix A")
    A_df = st.data_editor(
        pd.DataFrame(default_A, index=eq_names, columns=var_names), key=f"A_{n}"
    )
with c2:
    st.subheader("B")
    b_df = st.data_editor(pd.DataFrame({"b": default_b}, index=eq_names), key=f"b_{n}")
with c3:
    st.subheader("Initial x0")
    x0_df = st.data_editor(pd.DataFrame({"x0": np.zeros(n)}, index=var_names), key=f"x0_{n}")

c4, c5 = st.columns(2)
with c4:
    max_iter = int(st.number_input("Max number of iterations", min_value=1, value=10, step=1))
with c5:
    tol = st.number_input("Tolerance (Ea)", min_value=0.0, value=0.0005, step=0.0001, format="%.6f")

def diplay (name_funct):
    if st.button("Solve", type="primary"):

        if A_df.isnull().values.any() or b_df.isnull().values.any() or x0_df.isnull().values.any():
            st.error("Please fill in all cells (A, b and x0).")
            st.stop()

        A = A_df.to_numpy(dtype=float)
        b = b_df["b"].to_numpy(dtype=float)
        x0 = x0_df["x0"].to_numpy(dtype=float)

        dominant, bad_rows = check_diagonal_dominance(A)
        if not dominant:
            st.error(
                "Matrix A is NOT diagonally dominant "
                f"{name_funct} method is not guaranteed to converge, rearrange the equations "
                "so that the largest coefficients are on the diagonal."
            )
            st.stop()

        st.success("Matrix A is diagonally dominant.")

        df, converged = name_funct(A, b, x0, max_iter, tol)

        st.subheader("Iterations table")
        float_cols = [c for c in df.columns if c != "Iteration"]
        st.dataframe(
            df.style.format("{:.6f}", subset=float_cols, na_rep="—"),
            hide_index=True,
        )

        last = df.iloc[-1]
        if converged:
            st.success(f"{int(last['Iteration'])} iteration(s).    (Max Ea < {tol:g}).")
        else:
            st.success(f"{max_iter} iteration(s).      Max Ea = {last['Max Ea']:.6f}")

        st.subheader("Solution")
        sol = pd.DataFrame({"Variable": var_names, "Value": [last[v] for v in var_names]})
        st.dataframe(sol.style.format({"Value": "{:.6f}"}), hide_index=True)

choose = st.selectbox("Choose Methed" , ["Gauss— Jacobi Iteration Method", "Gauss —Seidal Iteration Method"])

if choose == "Gauss— Jacobi Iteration Method" :
    diplay(gauss_jacobi)

if choose == "Gauss —Seidal Iteration Method" :
    diplay(gauss_seidel)

