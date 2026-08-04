"""
gui/chat_widget.py — Scrollable chat area with message bubbles.
"""

import customtkinter as ctk
from datetime import datetime
from gui.theme import THEME, FONTS


class MessageBubble(ctk.CTkFrame):
    def __init__(self, parent, sender: str, text: str, **kwargs):
        is_user = sender == "user"
        super().__init__(
            parent,
            fg_color=THEME["bg_bubble_user"] if is_user else THEME["bg_bubble_ai"],
            corner_radius=12,
            border_width=1,
            border_color=THEME["border"],
            **kwargs,
        )

        # Sender label
        label_text = "You" if is_user else "🤖 JARVIS"
        label_color = THEME["text_user"] if is_user else THEME["text_ai"]

        ctk.CTkLabel(
            self,
            text=label_text,
            font=ctk.CTkFont(*FONTS["time"], weight="bold"),
            text_color=label_color,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(8, 2))

        # Message text
        ctk.CTkLabel(
            self,
            text=text,
            font=ctk.CTkFont(*FONTS["message"][:2]),
            text_color=THEME["text_primary"],
            wraplength=520,
            justify="left",
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(0, 6))

        # Timestamp
        ctk.CTkLabel(
            self,
            text=datetime.now().strftime("%H:%M"),
            font=ctk.CTkFont(*FONTS["time"]),
            text_color=THEME["text_secondary"],
            anchor="e",
        ).pack(anchor="e", padx=12, pady=(0, 6))


class ChatWidget(ctk.CTkScrollableFrame):
    def __init__(self, parent, **kwargs):
        super().__init__(
            parent,
            fg_color=THEME["bg_primary"],
            scrollbar_button_color=THEME["border"],
            scrollbar_button_hover_color=THEME["accent"],
            **kwargs,
        )
        self._messages: list[MessageBubble] = []

    def add_message(self, sender: str, text: str) -> None:
        bubble = MessageBubble(self, sender=sender, text=text)
        bubble.pack(
            fill="x",
            padx=16,
            pady=6,
            anchor="e" if sender == "user" else "w",
        )
        self._messages.append(bubble)
        self.after(50, self._scroll_bottom)

    def _scroll_bottom(self) -> None:
        self._parent_canvas.yview_moveto(1.0)

    def clear(self) -> None:
        for bubble in self._messages:
            bubble.destroy()
        self._messages.clear()
