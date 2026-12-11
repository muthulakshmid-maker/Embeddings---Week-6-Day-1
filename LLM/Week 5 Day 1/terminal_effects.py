import sys
import time
import threading


def spinner():
    symbols = ["|", "/", "-", "\\"]
    running = True

    def animate():
        index = 0
        while running:
            sys.stdout.write("\rLoading " + symbols[index % 4])
            sys.stdout.flush()
            index += 1
            time.sleep(0.2)

    thread = threading.Thread(target=animate)
    thread.start()

    time.sleep(3)

    running = False
    thread.join()

    print("\rLoading complete! ")


def typing_effect(text):
    for character in text:
        sys.stdout.write(character)
        sys.stdout.flush()
        time.sleep(0.05)

    print()


print("BONUS CHALLENGE")

spinner()

typing_effect("Welcome to Week 5 Day 1 - LLM Application Development!")
