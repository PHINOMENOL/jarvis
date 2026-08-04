"""
gui/app.py — JARVIS main application window.
"""

import asyncio
import threading
import customtkinter as ctk
from gui.chat_widget import ChatWidget
from gui.theme import THEME, FONTS


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class JarvisApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self._setup_window()
        self._build_ui()
        self._show_welcome()

    def _setup_window(self) -> None:
        self.title("JARVIS")
        self.geometry("720x600")
        self.minsize(500, 400)
        self.configure(fg_color=THEME["bg_primary"])
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

    def _build_ui(self) -> None:
        self._build_header()
        self._build_chat()
        self._build_input()

    def _build_header(self) -> None:
        header = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_secondary"],
            corner_radius=0,
        )
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="🤖",
            font=ctk.CTkFont(size=22),
        ).grid(row=0, column=0, padx=(16, 8), pady=12)

        ctk.CTkLabel(
            header,
            text="JARVIS",
            font=ctk.CTkFont(*FONTS["title"]),
            text_color=THEME["accent"],
        ).grid(row=0, column=1, sticky="w", pady=12)

        self._status_label = ctk.CTkLabel(
            header,
            text="● Online",
            font=ctk.CTkFont(*FONTS["time"]),
            text_color=THEME["success"],
        )
        self._status_label.grid(row=0, column=2, padx=16, pady=12)

    def _build_chat(self) -> None:
        self._chat = ChatWidget(self)
        self._chat.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)

    def _build_input(self) -> None:
        bar = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_secondary"],
            corner_radius=0,
        )
        bar.grid(row=2, column=0, sticky="ew")
        bar.grid_columnconfigure(0, weight=1)

        self._input = ctk.CTkEntry(
            bar,
            placeholder_text="Type a message...",
            font=ctk.CTkFont(*FONTS["input"][:2]),
            fg_color=THEME["bg_input"],
            border_color=THEME["border"],
            text_color=THEME["text_primary"],
            placeholder_text_color=THEME["text_secondary"],
            corner_radius=20,
            height=42,
        )
        self._input.grid(row=0, column=0, padx=(12, 8), pady=12, sticky="ew")
        self._input.bind("<Return>", lambda e: self._on_send())

        self._send_btn = ctk.CTkButton(
            bar,
            text="Send",
            font=ctk.CTkFont(*FONTS["input"][:2], weight="bold"),
            fg_color=THEME["accent"],
            hover_color=THEME["accent_hover"],
            text_color="#000000",
            corner_radius=20,
            height=42,
            width=80,
            command=self._on_send,
        )
        self._send_btn.grid(row=0, column=1, padx=(0, 12), pady=12)

    def _show_welcome(self) -> None:
        self._chat.add_message(
            "jarvis",
            "Habari! Mimi ni JARVIS — msaidizi wako wa AI. "
            "Nikusaidie nini leo?\n\n"
            "Unaweza kuniuliza:\n"
            "• system info — hali ya kompyuta yako\n"
            "• top processes — programu zinazotumia CPU\n"
            "• search [kitu] — tafuta mtandaoni",
        )

    def _on_send(self) -> None:
        text = self._input.get().strip()
        if not text:
            return
        self._input.delete(0, "end")
        self._chat.add_message("user", text)
        self._set_thinking(True)
        threading.Thread(
            target=self._run_agent,
            args=(text,),
            daemon=True,
        ).start()

    def _run_agent(self, text: str) -> None:
        try:
            response = asyncio.run(self._get_response(text))
        except Exception as e:
            response = f"⚠️ Hitilafu: {e}"
        self.after(0, self._on_response, response)

    async def _get_response(self, text: str) -> str:
        from plugins.base import plugin_loader
        plugin_loader.load_all()
        actions = plugin_loader.get_all_actions()

        text_lower = text.lower()
        for action in actions:
            for intent in action.intents:
                if intent in text_lower:
                    query = text_lower.replace(intent, "").strip()
                    return await action.execute({"query": query, "raw": text})

        return (
            "Sielewi ombi hilo. Jaribu:\n"
            "• system info\n"
            "• top processes\n"
            "• search [maneno yako]"
        )

    def _on_response(self, text: str) -> None:
        self._set_thinking(False)
        self._chat.add_message("jarvis", text)

    def _set_thinking(self, thinking: bool) -> None:
        if thinking:
            self._send_btn.configure(state="disabled", text="...")
            self._status_label.configure(
                text="● Thinking...", text_color=THEME["warning"]
            )
        else:
            self._send_btn.configure(state="normal", text="Send")
            self._status_label.configure(
                text="● Online", text_color=THEME["success"]
            )


def run() -> None:
    app = JarvisApp()
    app.mainloop()
