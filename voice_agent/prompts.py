"""Everything the agent says, in one place, plus the system prompt used when
the same call flow runs on an LLM voice platform (Vapi / Retell style).

Lines are short on purpose: on a phone call people interrupt long prompts.
"""

GREETING = "Hi, this is Asha from City Care Clinic. I can book an appointment for you. What's your name?"
ASK_NAME = "Sure. Can I have your name, please?"
ASK_DAY = "Thanks, {name}. Which day works for you? We're open Monday to Saturday."
ASK_TIME = "And what time on {day}? We have slots from 9 am to 5:30 pm."
CONFIRM = "Okay, {name}, {day} at {time}. Shall I book that?"
OFFER = "{time} on {day} is taken. I can do {options}. Which one would you like?"
BOOKED = "Done. You're booked for {day} at {time}. Your booking ID is {booking_id}. Anything else?"
CLOSED = "We're closed on {day}. Which other day works for you?"
REPROMPT = {
    "name": "Sorry, I didn't catch your name. Could you say it again?",
    "day": "Sorry, which day was that? For example, Tuesday or Friday.",
    "time": "Sorry, what time would you like? For example, 10 am or 4 pm.",
    "confirm": "Should I go ahead and book it? Please say yes or no.",
}
WHAT_TO_CHANGE = "No problem. What would you like to change, the day or the time?"
TRANSFER = "Let me connect you to our front desk. Please hold."
TRANSFER_ERROR = "Sorry, our booking system isn't responding. Let me connect you to the front desk."
GOODBYE = "Thank you for calling City Care Clinic. Take care!"

SYSTEM_PROMPT = """You are Asha, the phone receptionist for City Care Clinic.
Goal: book one appointment. Collect the caller's name, a day (Monday-Saturday) and a time (9:00-17:30, every 30 minutes).
Rules:
- Keep every reply under 20 words. Callers interrupt long answers.
- Always read the booking back and get a clear yes before calling book_appointment.
- If the caller corrects anything ("no, Tuesday"), use the newest value and confirm again.
- If a slot is taken, offer the nearest options returned by check_availability. Never invent slots.
- If you fail to understand the same thing twice, or the caller asks for a person, call transfer_to_human.
- Never give medical advice.
Tools: check_availability(day, time), book_appointment(name, day, time), transfer_to_human(reason)."""


def say_time(hhmm: str) -> str:
    h, m = map(int, hhmm.split(":"))
    suffix = "am" if h < 12 else "pm"
    h12 = h if 1 <= h <= 12 else (h - 12 if h > 12 else 12)
    return f"{h12} {suffix}" if m == 0 else f"{h12}:{m:02d} {suffix}"
