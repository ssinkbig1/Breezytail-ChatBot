const express = require("express");
const fs = require("fs");
const pdfParse = require("pdf-parse");
const OpenAI = require("openai");
const bodyParser = require("body-parser");
const path = require("path");
const PDF_DIR = process.env.PDF_DIR || path.join(__dirname, "pdfs");
const CACHE_FILE = path.join(process.env.CACHE_DIR || __dirname, "embeddings_cache.json");


// Hard-Coded API key. ***************CAREFUL*****************
const openai = new OpenAI({
  apiKey: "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"
});

const app = express();
app.use(express.static("public"));
app.use(bodyParser.json());

let chunks = [];       // text chunks
let vectors = [];      // embeddings
let chunkFiles = [];   // NEW: which PDF file each chunk comes from
const CACHE_FILE = path.join(__dirname, "embeddings_cache.json");

// ---- Cosine similarity helper ----
function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

// ---- Load and embed PDFs with incremental cache ----
async function loadPdfs() {
  let cache = { files: {} };

  if (fs.existsSync(CACHE_FILE)) {
    cache = JSON.parse(fs.readFileSync(CACHE_FILE, "utf-8"));
    console.log("⚡ Loaded existing cache.");
  }

  if (!fs.existsSync("./pdfs")) fs.mkdirSync("./pdfs");

  const pdfFiles = fs.readdirSync(PDF_DIR).filter(f => f.toLowerCase().endsWith(".pdf"));
  let updated = false;

  for (const file of pdfFiles) {
    if (cache.files[file]) {
      console.log(`✅ Using cached embeddings for: ${file}`);
    } else {
      console.log(`📄 Processing new PDF: ${file}`);
      const data = await pdfParse(fs.readFileSync(path.join(PDF_DIR, file)));
      const text = data.text;

      let fileChunks = [];
      let fileVectors = [];

      // chunk into ~300 chars for more precise context
      for (let i = 0; i < text.length; i += 300) {
        const chunk = text.slice(i, i + 300);
        if (chunk.trim().length === 0) continue;
        fileChunks.push(chunk);

        const emb = await openai.embeddings.create({
          model: "text-embedding-3-small",
          input: chunk
        });
        fileVectors.push(emb.data[0].embedding);
      }

      cache.files[file] = { chunks: fileChunks, vectors: fileVectors };
      updated = true;
      console.log(`🧠 Embedded and cached: ${file}`);
    }
  }

  // Remove deleted PDFs from cache
  for (const cachedFile of Object.keys(cache.files)) {
    if (!pdfFiles.includes(cachedFile)) {
      console.log(`🗑 Removing deleted file from cache: ${cachedFile}`);
      delete cache.files[cachedFile];
      updated = true;
    }
  }

  if (updated) {
    fs.writeFileSync(CACHE_FILE, JSON.stringify(cache));
    console.log("💾 Cache updated.");
  }

  // Flatten into memory
  chunks = [];
  vectors = [];
  chunkFiles = [];
  for (const file of Object.keys(cache.files)) {
    chunks.push(...cache.files[file].chunks);
    vectors.push(...cache.files[file].vectors);
    chunkFiles.push(...Array(cache.files[file].chunks.length).fill(file)); // track filenames
  }

  console.log("✅ Ready: PDFs loaded into memory.");
}

// ---- Chatbot endpoint ----
app.post("/ask", async (req, res) => {
  const { question } = req.body;
  let answer = "공식 홈페이지에 문의해 주세요";
  let source = "none";

  if (vectors.length > 0) {
    const qEmb = (await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: question
    })).data[0].embedding;

    const scores = vectors.map((v, i) => [i, cosineSim(qEmb, v)]);
    scores.sort((a, b) => b[1] - a[1]);
    const bestScore = scores[0][1];

    console.log("Top 5 scores:", scores.slice(0, 5));
	
    if (bestScore > 0.35) { // threshold
      const top = scores.slice(0, 3); // top 3 chunks
      const topChunks = top.map(([i]) => chunks[i]).join("\n\n");
      const topFiles = [...new Set(top.map(([i]) => chunkFiles[i]))];

      const completion = await openai.chat.completions.create({
        model: "gpt-4o-mini",
        messages: [
          {
            role: "system",
            content:
              "당신은 고객님의 질문에 제공된 문맥(Context) 안에서만 정확하게 답변하는 상담원입니다. 반드시 존댓말을 사용하고, 문맥에 없는 내용은 절대 제작하지 마세요."
          },
          { role: "user", content: `문맥:\n${topChunks}\n\n질문: ${question}` }
        ],
        temperature: 0.2
      });

      answer = completion.choices[0].message.content;
      source = topFiles; // return filenames
    }
  }

  res.json({ answer, source });
});

const PORT = 3000;
async function startServer() {
  try {
    await loadPdfs();
    app.listen(PORT, () => {
      console.log(`✅ 서버 실행됨: http://localhost:${PORT}`);
    });
  } catch (err) {
    console.error("서버 시작 중 오류:", err);
  }
}

startServer();