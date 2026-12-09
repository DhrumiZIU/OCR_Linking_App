import Foundation
import Vision
import AppKit
import ImageIO

struct BBox: Codable {
    let x: Double
    let y: Double
    let w: Double
    let h: Double
}

struct WordBox: Codable {
    let text: String
    let bbox: BBox
}

struct LineBox: Codable {
    let text: String
    let confidence: Double
    let bbox: BBox
    let words: [WordBox]
}

struct OcrResponse: Codable {
    let ok: Bool
    let error: String?
    let width: Int
    let height: Int
    let meanConfidence: Double
    let lines: [LineBox]
}

struct OcrRequest: Codable {
    let path: String
    let fast: Bool?
    let languageCorrection: Bool?
}

func convertToTopLeft(_ rect: CGRect) -> BBox {
    let x = max(0.0, min(1.0, Double(rect.origin.x)))
    let y = max(0.0, min(1.0, 1.0 - Double(rect.origin.y) - Double(rect.size.height)))
    let w = max(0.0, min(1.0 - x, Double(rect.size.width)))
    let h = max(0.0, min(1.0 - y, Double(rect.size.height)))
    return BBox(x: x, y: y, w: w, h: h)
}

func loadCGImage(from path: String) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        return nil
    }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

func extractWordRanges(in text: String) -> [Range<String.Index>] {
    var ranges: [Range<String.Index>] = []
    var start: String.Index? = nil
    for idx in text.indices {
        let ch = text[idx]
        if ch.isWhitespace {
            if let s = start {
                ranges.append(s..<idx)
                start = nil
            }
        } else if start == nil {
            start = idx
        }
    }
    if let s = start {
        ranges.append(s..<text.endIndex)
    }
    return ranges
}

func runOCR(path: String, fast: Bool, languageCorrection: Bool) -> OcrResponse {
    guard let cgImage = loadCGImage(from: path) else {
        return OcrResponse(
            ok: false,
            error: "Failed to decode image at \(path)",
            width: 0,
            height: 0,
            meanConfidence: 0.0,
            lines: []
        )
    }

    let width = cgImage.width
    let height = cgImage.height

    let request = VNRecognizeTextRequest()
    request.recognitionLevel = fast ? .fast : .accurate
    request.usesLanguageCorrection = languageCorrection
    if #available(macOS 13.0, *) {
        request.automaticallyDetectsLanguage = true
    }

    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return OcrResponse(
            ok: false,
            error: error.localizedDescription,
            width: width,
            height: height,
            meanConfidence: 0.0,
            lines: []
        )
    }

    let observations = request.results ?? []
    var lines: [LineBox] = []
    var confSum = 0.0

    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let lineText = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if lineText.isEmpty { continue }

        let lineConf = Double(candidate.confidence)
        confSum += lineConf
        let lineBBox = convertToTopLeft(obs.boundingBox)

        var wordBoxes: [WordBox] = []
        let fullStr = candidate.string
        for range in extractWordRanges(in: fullStr) {
            let token = String(fullStr[range])
            if let rectObs = try? candidate.boundingBox(for: range) {
                wordBoxes.append(WordBox(text: token, bbox: convertToTopLeft(rectObs.boundingBox)))
            }
        }

        lines.append(LineBox(
            text: lineText,
            confidence: lineConf,
            bbox: lineBBox,
            words: wordBoxes
        ))
    }

    // Sort reading order: top-to-bottom, then left-to-right within roughly same row
    lines.sort { a, b in
        let yTol = 0.012
        if abs(a.bbox.y - b.bbox.y) > yTol {
            return a.bbox.y < b.bbox.y
        }
        return a.bbox.x < b.bbox.x
    }

    let meanConf = lines.isEmpty ? 0.0 : (confSum / Double(lines.count))
    return OcrResponse(
        ok: true,
        error: nil,
        width: width,
        height: height,
        meanConfidence: meanConf,
        lines: lines
    )
}

let encoder = JSONEncoder()
let decoder = JSONDecoder()

func emitJSON(_ resp: OcrResponse) {
    if let data = try? encoder.encode(resp), let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

let args = CommandLine.arguments
if args.contains("--stdio") {
    while let line = readLine(strippingNewline: true) {
        if line.isEmpty { continue }
        autoreleasepool {
            guard let data = line.data(using: .utf8),
                  let req = try? decoder.decode(OcrRequest.self, from: data) else {
                emitJSON(OcrResponse(
                    ok: false,
                    error: "Invalid JSON request",
                    width: 0,
                    height: 0,
                    meanConfidence: 0.0,
                    lines: []
                ))
                return
            }
            let resp = runOCR(
                path: req.path,
                fast: req.fast ?? false,
                languageCorrection: req.languageCorrection ?? true
            )
            emitJSON(resp)
        }
    }
} else if args.count >= 2 {
    let path = args[1]
    let fast = args.contains("--fast")
    let noLangCorr = args.contains("--no-lang-corr")
    let resp = runOCR(path: path, fast: fast, languageCorrection: !noLangCorr)
    emitJSON(resp)
} else {
    emitJSON(OcrResponse(
        ok: false,
        error: "Usage: vision_ocr <image_path> [--fast] | vision_ocr --stdio",
        width: 0,
        height: 0,
        meanConfidence: 0.0,
        lines: []
    ))
    exit(1)
}
