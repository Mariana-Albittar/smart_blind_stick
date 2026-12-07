#include <Wire.h>
#include "Adafruit_VL53L0X.h"

Adafruit_VL53L0X lox = Adafruit_VL53L0X();

// 1. تعريف المنافذ
const int waterSensorPin = A0; // حساس كشف برك المياه
const int buttonPin = 2;       // زر التبديل بين المودين
const int vibePin = 8;         // محرك الاهتزاز

// 2. عتبات القياس
const int POTHOLE_CM = 65;       // مسافة أكبر من 65 سم = حفرة أو فراغ
const int STEP_UP_CM = 25;       // مسافة أقل من 25 سم = صعود رصيف أو عائق قريب
const int WATER_THRESHOLD = 150; // تجاوز هذا الرقم = ملامسة المياه

// 3. متغيرات التحكم بالأوضاع وتنظيم الطباعة
bool safetyMode = true; 
bool lastButtonState = HIGH;
unsigned long lastDebounceTime = 0;
const unsigned long debounceDelay = 200;

unsigned long lastPrintTime = 0; // لتنظيم طباعة الرسائل على الشاشة كل نصف ثانية

// نبضة اهتزاز تأكيدية عند ضغط زر التبديل
void vibeConfirmToggle() {
  digitalWrite(vibePin, HIGH);
  delay(200);
  digitalWrite(vibePin, LOW);
}

// 1. هزة بركة الماء: طويلة ومستمرة (500ms)
void vibeAlertWater() {
  digitalWrite(vibePin, HIGH);
  delay(500);
  digitalWrite(vibePin, LOW);
  delay(150);
}

// 2. هزة الحفرة: رعشة سريعة جداً ومتقطعة (50ms)
void vibeAlertPothole() {
  for (int i = 0; i < 4; i++) {
    digitalWrite(vibePin, HIGH);
    delay(50);
    digitalWrite(vibePin, LOW);
    delay(45);
  }
}

// 3. هزة العائق / صعود الرصيف: نبضتان بطيئتان متباعدتان
void vibeAlertStepUp() {
  digitalWrite(vibePin, HIGH);
  delay(150);
  digitalWrite(vibePin, LOW);
  delay(120);
  
  digitalWrite(vibePin, HIGH);
  delay(150);
  digitalWrite(vibePin, LOW);
  delay(450); // استراحة واضحة لتمييزها عن الرعشة السريعة
}

void setup() {
  Serial.begin(9600);
  Wire.begin();

  pinMode(buttonPin, INPUT_PULLUP);
  pinMode(vibePin, OUTPUT);
  digitalWrite(vibePin, LOW);

  if (!lox.begin()) {
    Serial.println("VL53L0X_INIT_FAILED");
  } else {
    Serial.println("VL53L0X_READY");
  }

  // اهتزاز مزدوج عند بدء التشغيل
  digitalWrite(vibePin, HIGH);
  delay(120);
  digitalWrite(vibePin, LOW);
  delay(100);
  digitalWrite(vibePin, HIGH);
  delay(120);
  digitalWrite(vibePin, LOW);

  Serial.println("SYSTEM_READY - MODE:HAZARD_DETECTION");
}

void loop() {
  // --- أولاً: فحص زر التبديل بين المودين ---
  int reading = digitalRead(buttonPin);
  if (reading == LOW && lastButtonState == HIGH && (millis() - lastDebounceTime) > debounceDelay) {
    safetyMode = !safetyMode;
    lastDebounceTime = millis();
    digitalWrite(vibePin, LOW);

    vibeConfirmToggle();

    if (safetyMode) {
      Serial.println("MODE:HAZARD_DETECTION");
    } else {
      Serial.println("CAPTURE"); // إشارة لبايثون لتشغيل الكاميرا
    }
  }
  lastButtonState = reading;

  // --- ثانياً: تنفيذ مهام المود المفعّل ---
  if (safetyMode) {
    int waterValue = analogRead(waterSensorPin);

    VL53L0X_RangingMeasurementData_t measure;
    lox.rangingTest(&measure, false);

    int distanceCm = 999;
    if (measure.RangeStatus != 4) {
      distanceCm = measure.RangeMilliMeter / 10;
    }

   // الأولوية 1: فحص الماء
    if (waterValue > WATER_THRESHOLD) {
      if (millis() - lastPrintTime > 1500) { // إرسال التنبيه الصوتي كل 1.5 ثانية حتى لا يتداخل الصوت
        Serial.println("WATER");
        lastPrintTime = millis();
      }
      vibeAlertWater();
    } 
    // الأولوية 2: فحص الحفر والفراغ
    else if (distanceCm >= POTHOLE_CM || measure.RangeStatus == 4) {
      if (millis() - lastPrintTime > 1500) {
        Serial.println("POTHOLE");
        lastPrintTime = millis();
      }
      vibeAlertPothole();
    } 
    // الأولوية 3: فحص صعود الرصيف أو اقتراب جسم
    else if (distanceCm <= STEP_UP_CM && distanceCm > 0) {
      if (millis() - lastPrintTime > 1500) {
        Serial.println("OBSTACLE");
        lastPrintTime = millis();
      }
      vibeAlertStepUp();
    } 
    // طريق آمن
    else {
      digitalWrite(vibePin, LOW);
      delay(30);
    }
  } else {
    // مود قراءة النصوص
    digitalWrite(vibePin, LOW);
    delay(100);
  }
}