"""Envoi manuel d’une alerte quand un résultat atteint le seuil e-mail."""
from email.errors import HeaderDefect
from email.headerregistry import Address
from email.message import EmailMessage
import logging
import smtplib
import ssl

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.views.language import tr


EMAIL_THRESHOLD = 0.50


def send_alert(settings, recipient, score, affected):
    message = EmailMessage()
    message["From"] = settings["sender"]
    message["To"] = recipient
    message["Subject"] = tr("Alerte de risque de panne", "Failure risk alert")
    message.set_content(tr(
        f"Score de panne maximal : {score:.1%}.\n"
        f"Observations à 50 % ou plus : {affected}.\n"
        "Ce score n’est pas calibré comme une probabilité de panne.",
        f"Highest failure score: {score:.1%}.\n"
        f"Observations at or above 50%: {affected}.\n"
        "This score is not calibrated as a failure probability.",
    ))
    host = settings["host"]
    port = int(settings.get("port", 465))
    context = ssl.create_default_context()
    if port == 465:
        server = smtplib.SMTP_SSL(host, port, timeout=10, context=context)
    else:
        server = smtplib.SMTP(host, port, timeout=10)
    with server:
        if port != 465:
            server.starttls(context=context)
        if settings.get("username"):
            server.login(settings["username"], settings["password"])
        server.send_message(message)


def show_email_alert(scores):
    high_scores = scores[scores >= EMAIL_THRESHOLD]
    if high_scores.empty:
        return
    with st.form("failure_email_alert"):
        st.caption(tr("Alerte par e-mail · score de 50 % ou plus", "Email alert · score at or above 50%"))
        raw_recipient = st.text_input(tr("Adresse e-mail du destinataire", "Recipient email address"),
                                      placeholder="nom@example.com", max_chars=254)
        submitted = st.form_submit_button(tr("Envoyer l’e-mail", "Send email"))
    if not submitted:
        return
    try:
        recipient = Address(addr_spec=raw_recipient.strip())
        if not recipient.domain or not recipient.username:
            raise ValueError("Missing address part")
    except (HeaderDefect, ValueError):
        st.error(tr("Saisis une adresse e-mail valide.", "Enter a valid email address."))
        return
    try:
        settings = st.secrets.get("smtp")
    except StreamlitSecretNotFoundError:
        settings = None
    if not settings or not settings.get("host") or not settings.get("sender"):
        st.warning(tr("Le service d’envoi d’e-mails n’est pas configuré.", "The email service is not configured."))
        return
    try:
        send_alert(settings, recipient, float(high_scores.max()), len(high_scores))
    except (OSError, KeyError, ValueError) as error:
        logging.getLogger(__name__).warning("Email alert failed: %s", type(error).__name__)
        st.error(tr("Impossible d’envoyer l’e-mail. Réessaie plus tard.", "Could not send the email. Try again later."))
    else:
        st.success(tr("E-mail envoyé.", "Email sent."))
