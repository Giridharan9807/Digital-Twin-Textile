"""
TexTwin AI
Backend Integration Test
"""

from textwin_ai import TexTwinAI


def main():

    ai = TexTwinAI()

    result = ai.predict(
        temperature=35.0,
        vibration=1.5,
        rpm=1200,
        humidity=60.0,
        power=4.5,
        running_hours=120.0
    )

    print("\nTexTwin AI Integration Test")
    print("=" * 40)

    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()