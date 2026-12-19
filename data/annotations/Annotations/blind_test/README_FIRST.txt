BLIND CONTROL TEST — নিজের annotation যাচাই
=============================================

কেন
----
তুমি ৯৩টা "Stone" ছবির সবগুলোতেই পাথর দেখতে পেয়েছ। এটা সত্যিও হতে পারে,
আবার confirmation bias-ও হতে পারে (লেবেল জানা থাকলে মস্তিষ্ক প্রমাণ খুঁজে নেয়)।

এই ৬০টা ছবি দিয়ে পার্থক্যটা মেপে ফেলা যায়।


এখানে কী আছে
-------------
  ৬০টা ছবি — BLIND_001.jpg থেকে BLIND_060.jpg
  ৩০টা Stone, ৩০টা Non-Stone — কিন্তু কোনটা কী তুমি জানো না
  হাসপাতাল অনুপাতে মেলানো (FA 9+9, ME 8+8, RA 13+13)
  প্রতিটা আলাদা রোগীর, এবং আগের ৯৩টার কোনোটাই এখানে নেই


⚠️  BLIND_KEY_do_not_open.csv খুলবে না
     (results/ ফোল্ডারে আছে — শেষ না হওয়া পর্যন্ত হাত দিও না)


কী করবে
--------
  ১. answer_sheet.csv খোলো
  ২. প্রতিটা ছবি দেখে your_call কলামে লেখো:

         STONE        — পাথর দেখতে পাচ্ছি
         NO_STONE     — পাথর নেই
         UNCERTAIN    — নিশ্চিত নই

  ৩. ঠিক আগের নিয়মেই বিচার করো (ANNOTATION_HOWTO.md §৩–৪)
  ৪. ⏱ ~২০ মিনিট
  ৫. শেষ হলে আমাকে বলো — key মিলিয়ে ফলাফল দেব


ফলাফলের অর্থ
-------------
  Non-Stone-এ ≤10% STONE বলেছ
      → ✅ তোমার চোখ নির্ভরযোগ্য। ৯৩/৯৩ সত্যিই পাথর।
        এটা নিজেই একটা আবিষ্কার: এই ডেটাসেটে slice নির্বাচিত,
        রোগী-পর্যায়ের label অন্ধভাবে বসানো নয়।

  Non-Stone-এ 10–30% STONE বলেছ
      → ⚠️ মাঝারি over-calling। প্রান্তিক কেসগুলো UNCERTAIN-এ সরাও।

  Non-Stone-এ >30% STONE বলেছ
      → 🔴 confirmation bias নিশ্চিত। ৯৩টা আবার করতে হবে —
        তবে এবার Non-Stone ছবি মিশিয়ে, blind অবস্থায়।


যেভাবেই হোক তুমি জিতছ
----------------------
  ভালো ফল  → তোমার annotation থিসিসে defensible, sensitivity/specificity সহ
  খারাপ ফল → বড় ভুল ছাপার আগেই ধরা পড়ল

  এবং যেকোনো ফলেই এটা থিসিসে যাবে:
    "Annotator reliability was assessed on a blinded 60-image control set
     (30 stone, 30 non-stone, hospital-matched), yielding sensitivity X%
     and specificity Y%."

  কোনো reviewer বা committee member এই সংখ্যা ছাড়া non-expert annotation
  বিশ্বাস করবেন না। এই ২০ মিনিটই তোমার XAI অধ্যায়টা বাঁচাবে।
