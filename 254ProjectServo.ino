#include <Servo.h>

Servo panServo;

// Pulse width in microseconds (1500us = 90 deg center)
float panMicros = 1500.0;
const float PAN_MIN_US = 900.0;
const float PAN_MAX_US = 2100.0;

const float SMOOTHING = 0.35; // Lower lag
float filteredErrorX = 0.0;

void setServoPosition() {
  panMicros = constrain(panMicros, PAN_MIN_US, PAN_MAX_US);
  panServo.writeMicroseconds((int)round(panMicros));
}

void setup() {
  Serial.begin(115200);
  panServo.attach(9);
  setServoPosition();
}

void loop() {
  if (Serial.available() > 0) {
    String data = Serial.readStringUntil('\n');
    data.trim();

    if (data.startsWith("<") && data.endsWith(">")) {
      String payload = data.substring(1, data.length() - 1);

      // Home
      if (payload == "HOME") {
        panMicros = 1500.0;
        filteredErrorX = 0.0;
        setServoPosition();
      }
      // Manual Jog: <J:d_pan>
      else if (payload.startsWith("J:")) {
        float dPan = payload.substring(2).toFloat() * 11.1; // ~11.1 us per deg
        panMicros += dPan;
        setServoPosition();
      }
      // Auto-Tracking: <T:err_x,Kp,deadzone,max_step>
      else if (payload.startsWith("T:")) {
        int c1 = payload.indexOf(',');
        int c2 = payload.indexOf(',', c1 + 1);
        int c3 = payload.indexOf(',', c2 + 1);

        if (c1 != -1 && c2 != -1 && c3 != -1) {
          float rawErrorX = payload.substring(2, c1).toFloat();
          float liveKp = payload.substring(c1 + 1, c2).toFloat();
          int liveDeadzone = payload.substring(c2 + 1, c3).toInt();
          float liveMaxStep = payload.substring(c3 + 1).toFloat();

          filteredErrorX = (SMOOTHING * rawErrorX) + ((1.0 - SMOOTHING) * filteredErrorX);

          if (abs(filteredErrorX) > liveDeadzone) {
            float panStep = constrain(filteredErrorX * liveKp, -liveMaxStep, liveMaxStep);
            panMicros -= panStep; // Change -= to += if servo direction is reversed
            setServoPosition();
          }
        }
      }
    }
  }
}