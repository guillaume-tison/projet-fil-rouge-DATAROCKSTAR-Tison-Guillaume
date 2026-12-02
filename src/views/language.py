"""Langue d’affichage de la session Streamlit."""
import streamlit as st


def tr(french: str, english: str) -> str:
    return english if st.session_state.get("display_language") == "en" else french
