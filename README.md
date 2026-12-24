# tangocr

[![version](https://img.shields.io/badge/version-v1.0.1-blue)](https://github.com/tangine/tangocr/releases)

손글씨 숫자의 특징을 측정하는 Go 및 TANGDOWN 함수입니다. 분류 규칙과 데이터셋 구조, 평가 결과는 [tangine/mnist](https://github.com/tangine/mnist)에서 확인할 수 있습니다.

## 특징 추출

[codeblock.Image](go/pkg/codeblock/types.go)는 검은 바탕에 흰 획으로 그린 28 × 28 이미지를 행 우선 순서로 784바이트에 저장합니다. 이미지 슬라이스를 [Extract](go/pkg/codeblock/extract.go)에 전달하면 이미지마다 587차원 벡터를 반환합니다.

```go
import "github.com/tangine/tangocr/go/pkg/codeblock"

func features(pixels [784]byte) codeblock.Features {
    return codeblock.Extract([]codeblock.Image{codeblock.Image(pixels)})[0]
}
```

위 예제는 입력 형식을 보여줍니다. 일부 채널은 같은 배치의 다른 이미지에 영향을 받습니다. 원래의 스케일을 재현하려면 데이터셋 순서를 지켜 연속된 200장씩 처리하세요. MNIST 시스템의 더 넓은 관측 범위는 [순위 계산 코드](https://github.com/tangine/mnist/blob/main/yongol/cli/custom/pkg/dataset/rank_digits.go)와 [MeasureStrokes](go/pkg/vision/strokes.go)를 참조하세요.

## 경합 검토

[Review.tangdown.md](tangdown/ocrdemo/Review.tangdown.md)는 표본별 예측과 후보 10개의 점수를 받습니다. 세 관점의 평균으로 순위를 매기고, 상위 두 후보의 차이가 0.05 이내이며 그중 하나가 현재 예측일 때 `selected`를 설정해 검토 대상으로 표시합니다. 예측은 유지합니다. 등록 함수와 입력은 [vision.Funcs](go/pkg/vision/funcs.go)에 있습니다. 다른 실험용 점수 함수도 제공하며 앱에서 사용할 함수를 선택합니다.

## Go 테스트

Go 1.27.5와 Git을 준비하고 빈 디렉터리에서 시작합니다. [모듈](go/go.mod)이 로컬 경로로 Tangine을 참조하므로 두 저장소를 나란히 둡니다.

```sh
git clone https://github.com/tangine/tangine.git
git clone https://github.com/tangine/tangocr.git
cd tangocr/go
GOWORK=off go test ./...
```

다른 모듈에서 `github.com/tangine/tangocr/go`를 가져올 때는 두 Go 모듈을 모두 워크스페이스에 포함하세요. 의존 모듈의 로컬 replace 설정은 상위 모듈에 전파되지 않습니다.

## TANGDOWN 예제 검사

[TANGDOWN CLI](https://github.com/tangine/tangdown)를 설치하고 `tangdown`를 PATH에 추가합니다. 앞서 사용한 디렉터리에서 아래 명령으로 저장소들의 상위 폴더에 공유 워크스페이스를 만듭니다. 기존 워크스페이스라면 `go work init` 대신 `go work use`로 빠진 모듈만 추가합니다.

```sh
cd ../..
for lib in tangstd tangbiz tangweb tangcore; do
  git clone "https://github.com/tangine/$lib.git"
done
go work init ./tangine/go ./tangocr/go ./tangstd/go ./tangbiz/go ./tangweb/go ./tangcore/go
cd tangocr/go
GOWORK=auto tangdown check md ../tangdown/ocrdemo
```

## 기여자

[박준우](https://github.com/park-jun-woo)가 설계와 개발을 이끌고 [OpenAI Codex](https://github.com/codex)가 구현과 문서 작성에 참여했습니다.

## 라이선스

[MIT](LICENSE). 의존성 관련 고지는 [NOTICE](NOTICE)를 참조하세요.
