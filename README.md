1. Install the Python packages with pip install -r requirments.txt.
2. Set the dataset folder in feature_extractor.py [name the variable or line that holds the path] to the folder containing the UTA-RLDD videos. The class label is read from each video’s file name [0 = Alert, 5 = Low Vigilance, 10 = Drowsy].
3. Run python feature_extractor.py. It extracts EAR, MAR and shoulder slump for every sampled frame and writes the feature file. It is resumable through processed_videos.json, so an interrupted run continues where it stopped. 
4. Run python train_models.py to train the Random Forest, XGBoost and GRU models on the subject-disjoint split (42 train, 9 validation and 9 test subjects, seed 42). Reports are written to training_report.json and the evidence/ folder. Then run python compare_models.py to score all three models on the same 19,718 held-out windows.
5. Run python train_models_mobile.py to train and export the dense, deep and GRU models to TensorFlow Lite. Copy wearysteer_dense.tflite and wearysteer_deep.tflite into Mobile/assets/models/. The scaling constants in the app must match wearysteer_scaler.pkl
6. To try the webcam demo, run python realtime_detector.py.
7. To build the app, open the Mobile/ folder, run flutter pub get, connect an Android phone with USB debugging enabled and run flutter run. 
