import streamlit as st 

st.set_page_config(
    page_title = "Solve Some Equations", 
    page_icon = "🔢"
)

st.title('Solve Some Equation. 🔢', text_alignment = "center")


st.subheader("You Can Choose in SideBar.")

st.write("### 1) 📈 Linear Regression" )
st.write("### 2) 📈 Exponential Regression")
st.write("### 3) 🔄 Guess Jacobi And Seidal Methods")
st.write("### 4) 🧮 Bi setcion Method")


