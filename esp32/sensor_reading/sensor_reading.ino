/*
 * ESP32 -> Flask backend (Version 1: AI runs on the laptop, ESP32 = sensors + pump)
 *
 * Every SEND_INTERVAL_MS: read sensors, POST JSON to /api/readings, obey the
 * {"pump":0|1,"duration_s":N} reply. Pin numbers and calibration are
 * PLACEHOLDERS - confirm with the ECE member's wiring.
 *
 * Libraries (Arduino Library Manager): ArduinoJson (v7), DHT sensor library (Adafruit),
 *                                      BH1750 (Christopher Laws)
 */
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <Wire.h>
#include <BH1750.h>
#include <time.h>

// ---------- EDIT THESE ----------
const char* WIFI_SSID = "YOUR_WIFI";
const char* WIFI_PASS = "YOUR_PASSWORD";
const char* SERVER    = "http://192.168.1.50:5000";   // laptop IP running app.py
const char* PLANT_ID  = "P01";
const int SOIL_PIN  = 34;       // capacitive soil sensor, ADC1 pin (ADC2 doesn't work with Wi-Fi)
const int DHT_PIN   = 4;
const int PUMP_PIN  = 26;       // to relay / MOSFET gate
const int SOIL_DRY  = 3200;     // raw ADC in dry air   - CALIBRATE
const int SOIL_WET  = 1300;     // raw ADC in water     - CALIBRATE
const unsigned long SEND_INTERVAL_MS = 10UL * 60UL * 1000UL;   // 10 min (match backend)
const int MAX_PUMP_S = 15;      // hard safety cap, independent of the server
// --------------------------------

DHT dht(DHT_PIN, DHT22);
BH1750 lightMeter;
int lastWatering = 0;            // reported in the NEXT reading (pump ran this interval)

float readSoilPct() {
  long sum = 0;
  for (int i = 0; i < 16; i++) { sum += analogRead(SOIL_PIN); delay(5); }
  float raw = sum / 16.0;
  float pct = 100.0 * (SOIL_DRY - raw) / (SOIL_DRY - SOIL_WET);
  return constrain(pct, 0, 100);
}

String timestamp() {               // "YYYY-MM-DD HH:MM" in IST via NTP
  struct tm t;
  if (!getLocalTime(&t, 2000)) return "";   // empty -> backend uses server time
  char buf[17];
  strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M", &t);
  return String(buf);
}

void runPump(int seconds) {
  seconds = constrain(seconds, 0, MAX_PUMP_S);
  if (seconds == 0) return;
  digitalWrite(PUMP_PIN, HIGH);
  delay(seconds * 1000UL);
  digitalWrite(PUMP_PIN, LOW);
  lastWatering = 1;
}

void connectWiFi() {
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) delay(500);
}

void setup() {
  Serial.begin(115200);
  pinMode(PUMP_PIN, OUTPUT);
  digitalWrite(PUMP_PIN, LOW);
  analogReadResolution(12);
  dht.begin();
  Wire.begin();
  lightMeter.begin();
  connectWiFi();
  configTime(19800, 0, "pool.ntp.org");    // IST = UTC+5:30
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) connectWiFi();

  float soil = readSoilPct();
  float temp = dht.readTemperature();
  float hum  = dht.readHumidity();
  float lux  = lightMeter.readLightLevel();

  if (isnan(temp) || isnan(hum) || lux < 0) {
    Serial.println("sensor read failed, retrying in 30 s");
    delay(30000);
    return;
  }

  JsonDocument doc;
  doc["timestamp"] = timestamp();
  doc["soil_moisture"] = soil;
  doc["temperature"] = temp;
  doc["humidity"] = hum;
  doc["light"] = lux;
  doc["watering"] = lastWatering;
  doc["plant_id"] = PLANT_ID;
  String body;
  serializeJson(doc, body);

  HTTPClient http;
  http.begin(String(SERVER) + "/api/readings");
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(8000);
  int code = http.POST(body);
  lastWatering = 0;
  if (code == 200) {
    JsonDocument resp;
    if (!deserializeJson(resp, http.getString())) {
      int pump = resp["pump"] | 0;
      int dur  = resp["duration_s"] | 0;
      Serial.printf("soil %.1f%% -> pump %d for %d s (%s)\n", soil, pump, dur,
                    (const char*)(resp["reason"] | ""));
      if (pump) runPump(dur);
    }
  } else {
    // Fail-safe: if the server is down, fall back to a simple threshold.
    Serial.printf("POST failed (%d); local fallback\n", code);
    if (soil < 30) runPump(5);
  }
  http.end();
  delay(SEND_INTERVAL_MS);
}
