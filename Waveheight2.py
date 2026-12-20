import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="SMB Wave Calculator")

st.title("SMB Wave Calculator")
st.write("Streamlit is running successfully!")

x = np.linspace(0, 10, 100)
y = np.sin(x)

fig, ax = plt.subplots()
ax.plot(x, y)
ax.set_title("Test wave")

st.pyplot(fig)

st.success("Matplotlib is working!")
