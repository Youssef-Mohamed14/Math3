import re
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd 
import streamlit as st

st.set_page_config(page_title="Exponential Regression", page_icon="📈", layout="centered")
st.title("📈 Exponential Regression (Non Least Squares)")
st.caption("Enter X and Y values separated by spaces or commas (e.g. 1 2 3 4 or 1, 2, 3, 4)")

def parse_numbers(text: str):
    """Convert a string like '1 2, 3' to a list of floats."""
    parts = [p for p in re.split(r"[,\s;]+", text.strip()) if p]
    return [float(p) for p in parts]


col1 , col2 = st.columns(2)

x_input = col1.text_input("X Values" , placeholder = "1 2 3 4 5")
y_input = col2.text_input("Y Values" , placeholder = "2 4 5 4 5")


if st.button("Sovle" , type= 'primary') : 
    st.session_state["Solved"] = True

if st.session_state.get('Solved'):
    try: 
        x = np.array(parse_numbers(x_input))
        y = np.array(parse_numbers(y_input))
    except:
        st.error("Please enter valid number only.")
        st.stop()

    if len(y) != len(x) : 
        st.error(f"The number of x Values ({len(x)}) must equal the number of the Y values ({len(y)}).")
        st.stop()
    if len(x) < 2 : 
        st.error("At least two data point are required.")
        st.stop()

    st.subheader( "The Equation: Y = A * e ^(B*X)",  text_alignment='center')
    data = pd.DataFrame({'X':x , 'Y':y})
    data["Yi"] = np.log(data.Y)
    data["X*Yi"] = data.X * data.Yi
    data["X^2"] = data.X**2

    Total = data.sum()
    count_num = data.X.count()
    
    demo = count_num * Total["X^2"] - Total["X"]**2
    if demo == 0 : 
        st.error("All X values are identical, so a regression line cannot be computed.")
        st.stop()

    a1 = (count_num * Total["X*Yi"] - Total["X"] * Total["Yi"])/ demo
    a0 = data['Yi'].mean() - a1*data['X'].mean()
    A = np.exp(a0)
    data["Yprid"] = A * np.exp(a1* data['X'])
    data['Error'] = data['Y'] - data['Yprid']

    st.subheader("Table")
    st.dataframe(data,use_container_width=True)

    st.write("Sums  :")
    st.dataframe(Total.to_frame("Total").T[["X","Y","Yi","X*Yi","X^2"]],use_container_width=True)

    st.subheader("Result")
    col1 , col2 = st.columns(2)
    col1.metric("a1:" , f"{a1:.4f}")
    col2.metric("a0:" , f"{a0:.4f}")
    col3, col4 = st.columns(2)
    col3.metric("A" , f"{A:0.4f}")
    col4.metric("B" , f"{a1:0.4f}")

    st.success(f"Final Equation: Y = {A:.4f} * e ^ ({a1:0.4f} * x)")

    st.subheader("Graph")
    plt.style.use('ggplot')
    fig , ax = plt.subplots()
    ax.scatter(data.X , data["Y"] , c = 'b' , label = "Data")
    ax.plot(data["X"] , data["Yprid"], c = 'g' , label = "Non-Rregression" )
    ax.legend()
    st.pyplot(fig)


    st.subheader("Test (optional)")
    do_test = st.checkbox("Test the model on a custom X value")
    x_test = y_test = None
    if do_test:
        x_test = st.number_input("X value to test", value=0.00)
        y_test = a0 + a1 * x_test
        st.info(f"y_test = {y_test:.2f}  (at x = {x_test:g})")