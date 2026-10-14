import re
import time
import threading
import traceback
from collections import deque

import cv2
import numpy as np
import pygame


class ReaderMode:
    """وضع قراءة النصوص (OCR) كامل بكلاس واحد.

    بياخد إطار بشكل دوري، بيجمّده، بيقرا أقرب نص فيه، وبيحكيه.
    نموذج EasyOCR بينحمّل أول مرة بتدخلي فيها الوضع (مش عند تشغيل البرنامج)،
    فوضع الكشف بيشتغل حتى لو نماذج الـ OCR لسا ما نزلت.

    الاستخدام:
        reader = ReaderMode(detector)
        reader.start()                        # دخول الوضع (بترجّع False إذا فشل تحميل الـ OCR)
        shown = reader.update(frame, depth)   # كل إطار (بترجّع الصورة المرسومة)
        reader.capture_now()                  # التقاط وقراءة فوراً
        reader.stop()                         # خروج
    """

    def __init__(self, detector,
                 languages=('ar', 'en'),
                 min_conf=0.4,      # أقل ثقة مقبولة للنص
                 interval_sec=30,   # كل كم ثانية يلتقط تلقائياً
                 retry_sec=3,       # إذا ما لقى نص، يعيد بعد كم ثانية
                 hold_sec=2,        # مدة بقاء الصورة مجمّدة بعد النتيجة
                 buffer_size=5,     # عدد الإطارات الأخيرة لاختيار الأوضح
                 min_frames=3):     # أقل عدد إطارات قبل الالتقاط
        self.detector = detector
        self.languages = list(languages)
        self.min_conf = min_conf
        self.interval_sec = interval_sec
        self.retry_sec = retry_sec
        self.hold_sec = hold_sec
        self.min_frames = min_frames

        self.active = False
        self._ocr = None                     # EasyOCR (بينحمّل لاحقاً)
        self._buffer = deque(maxlen=buffer_size)   # (وضوح، صورة، عمق)
        self._sub = 'live'          # 'live' = انتظار الالتقاط | 'busy' = صورة مجمّدة
        self._next_capture = 0.0
        self._hold_until = None
        self._frozen_img = None
        self._state = {'result': None, 'done': False}
        self._last_text = None
        self._force_capture = False

    # ================== التحكم بالوضع ==================
    def start(self):
        """دخول الوضع. بترجّع True إذا نجح، و False إذا الـ OCR ما قدر يتحمّل."""
        if not self._load_ocr():
            return False
        self.active = True
        self._reset()
        self._next_capture = 0.0          # التقاط فوري أول ما يتجمّع كم إطار
        self._stop_audio()
        print("دخلنا وضع قراءة النصوص")
        return True

    def stop(self):
        self.active = False
        self._reset()
        self._stop_audio()
        print("رجعنا لوضع الكشف")

    def capture_now(self):
        """التقاط وقراءة فورية (بتقرا حتى لو نفس النص)"""
        if self.active and self._sub == 'live':
            self._force_capture = True

    # ================== كل إطار ==================
    def update(self, frame, depth_array):
        """بتنادي عليها كل إطار وهو بوضع القراءة. بترجّع الصورة اللي لازم تنعرض."""
        now = time.time()

        if self._sub == 'live':
            self._buffer.append((self._sharpness(frame), frame.copy(), depth_array.copy()))
            shown = frame.copy()
            remaining = max(0, int(self._next_capture - now))
            self._draw_status(shown, f"READER MODE | next in {remaining}s | 'r' now, '1' detector")

            ready = len(self._buffer) >= self.min_frames
            if ready and (self._force_capture or now >= self._next_capture):
                self._start_capture()
            return shown

        # busy: الصورة مجمّدة
        shown = self._frozen_img.copy()
        if not self._state['done']:
            self._draw_status(shown, "Reading text...")
            return shown

        result = self._state['result']
        if result:
            for (x1, y1, x2, y2) in result['boxes']:
                cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 2)
            self._draw_status(shown, "TEXT FOUND", (0, 255, 0))
        else:
            self._draw_status(shown, "NO TEXT", (0, 0, 255))

        if self._hold_until is None:
            self._hold_until = now + self.hold_sec
            self._next_capture = now + (self.interval_sec if result else self.retry_sec)
        elif now >= self._hold_until:
            self._sub = 'live'
            self._hold_until = None
            self._buffer.clear()
        return shown

    # ================== الالتقاط والقراءة ==================
    def _start_capture(self):
        manual = self._force_capture
        self._force_capture = False

        # نختار الأوضح من آخر الإطارات
        _, img, depth = max(self._buffer, key=lambda b: b[0])
        self._frozen_img = img
        self._state = {'result': None, 'done': False}
        self._sub = 'busy'
        self._hold_until = None

        threading.Thread(
            target=self._read_job,
            args=(img.copy(), depth, self._state, manual),
            daemon=True,
        ).start()

    def _read_job(self, frame, depth_array, state, manual):
        """بتشتغل بخيط منفصل على الصورة المجمّدة"""
        try:
            result = self._read_nearest(
                frame, depth_array,
                use_real_depth=(self.detector.pipeline is not None))
            state['result'] = result
            state['done'] = True

            if result is None:
                print("ما لقيت نص واضح")
                # بالقراءة التلقائية بنسكت، وبنحكي بس إذا ضغطتي الزر
                msg, lang, speak = "No text found", "en", manual
            else:
                text = result['text']
                print(f"النص: {text}")
                msg, lang = text, result['lang']
                # التلقائية ما بتعيد نفس النص، واليدوية بتقراه دايماً
                speak = manual or text != self._last_text
                self._last_text = text

            if speak:
                waited = 0
                while self.detector.is_speaking and waited < 5:
                    time.sleep(0.1)
                    waited += 0.1
                self.detector.speak_text(msg, lang=lang)
        except Exception:
            traceback.print_exc()
            state['result'] = None
            state['done'] = True

    # ================== الـ OCR ==================
    def _load_ocr(self):
        if self._ocr is not None:
            return True
        try:
            import easyocr  # استيراد هون عشان ما يبطّئ البرنامج إذا ما انستخدم
            print("جاري تحميل نموذج قراءة النصوص (أول مرة بينزّل ملفات)...")
            self._ocr = easyocr.Reader(self.languages, gpu=(self.detector.device == 'cuda'))
            return True
        except Exception as e:
            print(f"ما قدرت أحمّل نموذج قراءة النصوص: {e}")
            print("تأكدي من الإنترنت ومن تنزيل النماذج، وضل وضع الكشف شغّال.")
            return False

    def _read_nearest(self, frame, depth_array=None, use_real_depth=False):
        """بترجع {'text', 'lang', 'dist', 'boxes'} لأقرب نص، أو None إذا ما لقت نص"""
        results = self._ocr.readtext(frame)

        items = []
        for box, text, conf in results:
            text = text.strip()
            if conf < self.min_conf or not text:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x1, x2, y1, y2 = int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys))
            dist = None
            if use_real_depth and depth_array is not None:
                dist = self._box_distance(depth_array, x1, y1, x2, y2)
            items.append({
                'text': text, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'area': (x2 - x1) * (y2 - y1), 'dist': dist,
            })

        if not items:
            return None

        # اختيار النصوص الأقرب
        with_dist = [i for i in items if i['dist'] is not None]
        if with_dist:
            nearest = min(i['dist'] for i in with_dist)
            selected = [i for i in with_dist if i['dist'] <= nearest + 0.5]
            dist_out = nearest
        else:
            # بدون عمق: النص الأكبر بالصورة هو الأقرب غالباً
            max_area = max(i['area'] for i in items)
            selected = [i for i in items if i['area'] >= 0.3 * max_area]
            dist_out = None

        # ترتيب القراءة: من فوق لتحت، وضمن السطر يمين->يسار للعربي وشمال->يمين للإنجليزي
        is_arabic = self._detect_lang(' '.join(i['text'] for i in selected)) == 'ar'
        selected.sort(key=lambda i: (round(i['y1'] / 30), -i['x1'] if is_arabic else i['x1']))

        full_text = ' '.join(i['text'] for i in selected)
        boxes = [(i['x1'], i['y1'], i['x2'], i['y2']) for i in selected]
        return {'text': full_text, 'lang': self._detect_lang(full_text),
                'dist': dist_out, 'boxes': boxes}

    # ================== أدوات مساعدة ==================
    def _reset(self):
        self._buffer.clear()
        self._sub = 'live'
        self._hold_until = None
        self._frozen_img = None
        self._force_capture = False

    @staticmethod
    def _detect_lang(text):
        """عربي إذا في حروف عربية، وإلا إنجليزي"""
        return 'ar' if re.search(r'[\u0600-\u06FF]', text) else 'en'

    @staticmethod
    def _box_distance(depth_array, x1, y1, x2, y2):
        """وسيط المسافة (متر) داخل صندوق النص من خريطة العمق"""
        h, w = depth_array.shape
        x1, x2 = max(x1, 0), min(x2, w)
        y1, y2 = max(y1, 0), min(y2, h)
        if x2 <= x1 or y2 <= y1:
            return None
        region = depth_array[y1:y2, x1:x2]
        valid = region[region > 0]
        if valid.size == 0:
            return None
        return float(np.median(valid)) / 1000.0

    @staticmethod
    def _stop_audio():
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()

    @staticmethod
    def _sharpness(img):
        """درجة الوضوح: كل ما كبرت الصورة أوضح (أقل اهتزاز)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    @staticmethod
    def _draw_status(img, text, color=(0, 255, 255)):
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)