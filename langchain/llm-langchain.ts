import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import * as dotenv from "dotenv";

dotenv.config();

const llm = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    temperature: 0,
    maxRetries: 2,
    apiKey: process.env.GEMINI_KEY
})

async function runAgent() {
    try {
        const llm_content = await llm.invoke([
            ["system", "You are a helpful assistant."],
            ["user", "Write a poem about the moon."]
        ])
        console.log(llm_content.content);
    } catch (error: any) {
        console.error("Agent Error:", error.message, error.stack);
    }
}

runAgent();