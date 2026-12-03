import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:wearysteer/widgets/alarm_overlay.dart';

Future<void> pumpOverlay(
    WidgetTester tester, {
      required VoidCallback onDismiss,
      required VoidCallback onFalseAlarm,
    }) async {
  tester.view.physicalSize = const Size(800, 1600);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);

  await tester.pumpWidget(
    MaterialApp(
      home: Scaffold(
        body: AlarmOverlay(
          violations: 2,
          onDismiss: onDismiss,
          onFalseAlarm: onFalseAlarm,
        ),
      ),
    ),
  );
  await tester.pump(); // the overlay animates forever: never pumpAndSettle
}

void main() {
  testWidgets('alarm overlay explains the alarm and dismisses on tap', (tester) async {
    var dismissed = false;
    var falseAlarm = false;
    await pumpOverlay(
      tester,
      onDismiss: () => dismissed = true,
      onFalseAlarm: () => falseAlarm = true,
    );

    expect(find.text('DROWSINESS ALARM'), findsOneWidget);
    expect(find.textContaining('Alarms this session: 2'), findsOneWidget);

    await tester.tap(find.text("I'M AWAKE — STOP ALARM"));
    expect(dismissed, isTrue);
    expect(falseAlarm, isFalse);
  });

  testWidgets('alarm overlay can be marked as a false alarm', (tester) async {
    var dismissed = false;
    var falseAlarm = false;
    await pumpOverlay(
      tester,
      onDismiss: () => dismissed = true,
      onFalseAlarm: () => falseAlarm = true,
    );

    await tester.tap(find.text('FALSE ALARM'));
    expect(falseAlarm, isTrue);
    expect(dismissed, isFalse);
  });
}