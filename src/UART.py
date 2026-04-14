import serial
import time


# === BRAKE: STOP complet ===
def uart_brake(port="COM3", baud=9600):
    try:
        ser = serial.Serial(port, baudrate=baud, timeout=1, write_timeout=1)
        time.sleep(0.2)

        ser.write(b"STOP\r\n")   # STOP TOTAL
        ser.flush()
        print("[UART] STOP trimis (BRAKE)")

        time.sleep(0.2)

       
        ser.close()

    except Exception as e:
        print("[UART] Eroare BRAKE:", e)



# === CRUISE: doar MF (mers înainte), fără STOP ===
def uart_cruise(port="COM3", baud=9600):
    try:
        ser = serial.Serial(port, baudrate=baud, timeout=1, write_timeout=1)
        time.sleep(0.2)

        ser.write(b"MF\r\nSP100\r\n")   # MF + SP100
        ser.flush()
        print("[UART] MF trimis (CRUISE)")
        print("SP100")

        ser.close()

    except Exception as e:
        print("[UART] Eroare CRUISE:", e)
