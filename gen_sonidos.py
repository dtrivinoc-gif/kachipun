import sys, os, math, wave, struct

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
SR = 22050


def nota(freq, dur, vol, armonico):
    n = int(SR * dur)
    datos = []
    for i in range(n):
        t = i / SR
        ataque = min(1.0, i / (SR * 0.01))
        cierre = min(1.0, (n - i) / (SR * 0.01))
        env = ataque * cierre * math.exp(-3.0 * t / dur)
        v = math.sin(2 * math.pi * freq * t)
        v += armonico * math.sin(4 * math.pi * freq * t)
        datos.append(vol * env * v / (1 + armonico))
    return datos


def guardar(nombre, notas):
    datos = []
    for f, d, v, a in notas:
        datos += nota(f, d, v, a)
    with wave.open(os.path.join(out, nombre), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(
            struct.pack("<h", int(max(-1, min(1, x)) * 32767)) for x in datos))


# Gana el usuario: arpegio ascendente alegre (Do-Mi-Sol-Do)
guardar("win.wav", [
    (523.25, 0.09, 0.6, 0.4),
    (659.25, 0.09, 0.6, 0.4),
    (783.99, 0.09, 0.6, 0.4),
    (1046.50, 0.30, 0.6, 0.4),
])

# Pierde el usuario: arpegio descendente suave (Sol-Mi-Do)
guardar("lose.wav", [
    (392.00, 0.16, 0.45, 0.1),
    (329.63, 0.16, 0.45, 0.1),
    (261.63, 0.40, 0.45, 0.1),
])
