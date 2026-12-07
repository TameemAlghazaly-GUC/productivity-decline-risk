from __future__ import annotations

import os
import smtplib
import ssl
from abc import ABC, abstractmethod
from email.message import EmailMessage
from typing import List

from .schemas import EmailNotification


class EmailSender(ABC):
    """Interface for sending notifications; the host system can provide its own implementation."""

    @abstractmethod
    def send_email(self, email: EmailNotification) -> None:
        ...

    def send_bulk(self, emails: List[EmailNotification]) -> None:
        for e in emails:
            self.send_email(e)


class ConsoleEmailSender(EmailSender):
    """Default for demonstrations: prints notifications to the console instead of sending them."""

    def send_email(self, email: EmailNotification) -> None:
        print(f"\n--- Email notification ---\nTo: {email.to}\nSubject: {email.subject}\n\n{email.body}\n--- End ---\n")


class SmtpEmailSender(EmailSender):
    """
    SMTP sender. Credentials are read from environment variables and are never stored in the code:
    SMTP_HOST, SMTP_PORT, SMTP_USERNAME, SMTP_PASSWORD, SMTP_FROM_EMAIL, SMTP_FROM_NAME,
    SMTP_STARTTLS (default "true"; set "false" only for a local test mail server).
    """

    def __init__(self) -> None:
        self.host = os.environ['SMTP_HOST']
        self.port = int(os.getenv('SMTP_PORT', '587'))
        self.username = os.getenv('SMTP_USERNAME', '')
        self.password = os.getenv('SMTP_PASSWORD', '')
        self.starttls = os.getenv('SMTP_STARTTLS', 'true').lower() != 'false'
        self.from_email = os.getenv('SMTP_FROM_EMAIL', self.username)
        self.from_name = os.getenv('SMTP_FROM_NAME', 'Productivity Assistant')

    def send_email(self, email: EmailNotification) -> None:
        msg = EmailMessage()
        msg['From'] = f"{self.from_name} <{self.from_email}>"
        msg['To'] = email.to
        msg['Subject'] = email.subject
        msg.set_content(email.body)
        if email.html_body:
            msg.add_alternative(email.html_body, subtype='html')
        with smtplib.SMTP(self.host, self.port) as server:
            if self.starttls:
                server.starttls(context=ssl.create_default_context())
            if self.username:
                server.login(self.username, self.password)
            server.send_message(msg)


def default_email_sender() -> EmailSender:
    """Use SMTP only when it is configured through environment variables; otherwise print to console."""
    return SmtpEmailSender() if os.getenv('SMTP_HOST') else ConsoleEmailSender()
