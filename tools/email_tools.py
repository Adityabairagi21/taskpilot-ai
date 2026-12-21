"""Email drafting and sending. Sending ALWAYS needs human approval. With SMTP configured it really
sends; without SMTP the approved message is written to outputs/emails/outbox and reported as not delivered."""
from __future__ import annotations

import json
import smtplib
import uuid
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

from pydantic import EmailStr, Field

from database import repository as repo
from tools.base import StrictArgs, ToolContext, ToolError, ToolSpec, TransientToolError


class DraftArgs(StrictArgs):
    to: list[EmailStr] = Field(min_length=1, max_length=10)
    subject: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=10, max_length=10000)
    attachments: list[str] = Field(default_factory=list, max_length=5,
                                   description="Paths of files the agent created (e.g. the report PDF).")


class SendArgs(StrictArgs):
    draft_id: str = Field(pattern=r"^draft_[a-f0-9]{8}$", description="The id returned by draft_email.")


def _emails_dir(ctx: ToolContext) -> Path:
    return ctx.settings.output_dir / "emails"


def _check_attachment(ctx: ToolContext, raw: str) -> Path:
    p = Path(raw.replace("\\", "/"))
    out = ctx.settings.output_dir.resolve()
    candidate = (p if p.is_absolute() else out / p).resolve()
    if not candidate.is_file():
        matches = list(out.rglob(p.name))
        candidate = matches[0].resolve() if matches else candidate
    if not candidate.is_file() or not candidate.is_relative_to(out):
        raise ToolError(f"Attachment '{raw}' was not found in the outputs folder.")
    return candidate


def draft_email(ctx: ToolContext, args: DraftArgs) -> dict:
    attachments = [str(_check_attachment(ctx, a)) for a in args.attachments]
    draft_id = f"draft_{uuid.uuid4().hex[:8]}"
    draft = {"id": draft_id, "to": [str(t) for t in args.to], "subject": args.subject, "body": args.body,
             "attachments": attachments, "created": datetime.now().isoformat(timespec="seconds"), "status": "draft"}
    path = _emails_dir(ctx) / f"{draft_id}.json"
    path.write_text(json.dumps(draft, indent=2), encoding="utf-8")
    repo.add_artifact(ctx.objective_id, "email_draft", args.subject, str(path))
    return {"draft_id": draft_id, "saved": str(path), "to": draft["to"], "subject": args.subject,
            "attachments": [Path(a).name for a in attachments],
            "next_step": "Call send_email with this draft_id to send it. A human must approve sending."}


def load_draft(ctx: ToolContext, draft_id: str) -> dict:
    path = _emails_dir(ctx) / f"{draft_id}.json"
    if not path.exists():
        raise ToolError(f"Email draft '{draft_id}' does not exist. Create it with draft_email first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_message(ctx: ToolContext, draft: dict) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = ctx.settings.smtp_from or "taskpilot@localhost"
    msg["To"] = ", ".join(draft["to"])
    msg["Subject"] = draft["subject"]
    msg.set_content(draft["body"])
    for a in draft["attachments"]:
        p = Path(a)
        subtype = "pdf" if p.suffix.lower() == ".pdf" else "octet-stream"
        msg.add_attachment(p.read_bytes(), maintype="application", subtype=subtype, filename=p.name)
    return msg


def send_email(ctx: ToolContext, args: SendArgs) -> dict:
    draft = load_draft(ctx, args.draft_id)
    if draft.get("status") == "sent":
        return {"draft_id": args.draft_id, "status": "already_sent"}
    msg = _build_message(ctx, draft)
    s = ctx.settings
    if s.smtp_configured:
        try:
            with smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=s.http_timeout) as smtp:
                smtp.starttls()
                if s.smtp_user:
                    smtp.login(s.smtp_user, s.smtp_password)
                smtp.send_message(msg)
        except (smtplib.SMTPServerDisconnected, smtplib.SMTPConnectError, TimeoutError, OSError) as exc:
            raise TransientToolError(f"Could not reach the mail server ({type(exc).__name__}).") from exc
        except smtplib.SMTPException as exc:
            raise ToolError(f"The mail server refused the message ({type(exc).__name__}).") from exc
        status, delivered = "sent", True
    else:
        status, delivered = "queued_in_outbox", False
    outbox = _emails_dir(ctx) / "outbox"
    outbox.mkdir(exist_ok=True)
    eml = outbox / f"{args.draft_id}.eml"
    eml.write_bytes(bytes(msg))
    draft["status"] = "sent" if delivered else "approved_not_delivered"
    (_emails_dir(ctx) / f"{args.draft_id}.json").write_text(json.dumps(draft, indent=2), encoding="utf-8")
    repo.add_artifact(ctx.objective_id, "email_sent" if delivered else "email_outbox", draft["subject"], str(eml))
    note = ("Delivered through SMTP." if delivered else
            "SMTP is not configured, so the approved email was NOT delivered. It was saved as an .eml file "
            "in the outbox; set SMTP_* in .env to deliver for real.")
    return {"draft_id": args.draft_id, "status": status, "delivered": delivered, "to": draft["to"],
            "eml_file": str(eml), "note": note}


def sending_needs_approval(ctx: ToolContext, args: SendArgs) -> str:
    try:
        d = load_draft(ctx, args.draft_id)
        target = ", ".join(d["to"])
        return f"Send the email “{d['subject']}” to {target}" + (
            f" with {len(d['attachments'])} attachment(s)." if d["attachments"] else ".")
    except ToolError:
        return f"Send email draft {args.draft_id}."


TOOLS = [
    ToolSpec("draft_email", "Write an email draft (recipients, subject, body, optional attachments from outputs). "
             "Drafting does not send anything.", DraftArgs, draft_email, "email"),
    ToolSpec("send_email", "Send a previously drafted email. The workflow pauses for human approval first.",
             SendArgs, send_email, "email", approval_reason=sending_needs_approval),
]
