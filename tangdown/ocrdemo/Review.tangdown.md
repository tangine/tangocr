# 숫자 경합 재검토

각 표본에는 정수형 예측값 prediction과 숫자 열 개의 options가 있다. 세 관측값 raw, half, full의 평균으로 두 후보를 찾는다.
1·2위 차이가 0.05 이하일 때만 재검토한다. 기존 예측이 두 후보 밖에 있으면 두 후보만 놓고 재검토할 수 없다.
이 문턱은 예시다. 표본의 selected 표시만 갱신한다.

## tangdown:주제
- 이 문서는 `ocrdemo` 의 `Review` 이다

## tangdown:참조
- `시각` 은 `pkg/vision` 에서 참조한다
- `비교` 는 `tangstd/expression` 에서 참조한다

## tangdown:규칙
- `근소한차이` 는 {value: 맥락["sample"]["gap"], target: 0.05} 을 기준으로 하는 `비교`.`IsAtMost` 쓰는 규칙이다
- `후보밖` 은 {value: 맥락["sample"]["valid"], target: 1} 을 기준으로 하는 `비교`.`IsLessThan` 쓰는 규칙이다

## tangdown:사안
- `재검토대상` 의 경우에
  1. `근소한차이` 는 일반 규칙이다
  2. `후보밖` 은 예외 규칙이다
  3. `후보밖` 이면 `근소한차이` 무효다

## tangdown:업무
- `ReviewPairs` 를 한다면
  1. `samples` 는 필수다
  2. {samples: 맥락["samples"]} 로 `시각`.`PairRanks` 한다
  3. 맥락["samples"] 의 각 `sample` 에 대하여
    1. `재검토대상` 이면 {sample: 맥락["sample"]} 로 `시각`.`SelectPair` 한다
