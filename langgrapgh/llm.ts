import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { tool } from "@langchain/core/tools";
import { AIMessage, HumanMessage, SystemMessage } from "@langchain/core/messages";
import {
    MessagesAnnotation,
    StateGraph,
    START,
    END,
    type GraphNode,
    type ConditionalEdgeRouter,
} from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import * as z from "zod";
import * as dotenv from "dotenv";

dotenv.config();

const llm = new ChatGoogleGenerativeAI({
    model: "gemini-2.5-flash",
    temperature: 0,
    maxRetries: 2,
    apiKey: process.env.GEMINI_KEY,
});

// Define tools
const add = tool(({ a, b }) => a + b, {
    name: "add",
    description: "Add two numbers",
    schema: z.object({
        a: z.number().describe("First number"),
        b: z.number().describe("Second number"),
    }),
});

const multiply = tool(({ a, b }) => a * b, {
    name: "multiply",
    description: "Multiply two numbers",
    schema: z.object({
        a: z.number().describe("First number"),
        b: z.number().describe("Second number"),
    }),
});

const divide = tool(({ a, b }) => a / b, {
    name: "divide",
    description: "Divide two numbers",
    schema: z.object({
        a: z.number().describe("First number"),
        b: z.number().describe("Second number"),
    }),
});

// Augment the LLM with tools
const toolsByName = {
    [add.name]: add,
    [multiply.name]: multiply,
    [divide.name]: divide,
};

const tools = Object.values(toolsByName);
const llmWithTools = llm.bindTools(tools);
const toolNode = new ToolNode(tools);

const llmCall: GraphNode<typeof MessagesAnnotation> = async (state) => {
    const response = await llmWithTools.invoke([
        new SystemMessage(
            "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
        ),
        ...state.messages,
    ]);
    return {
        messages: [response],
    };
};

const shouldContinue: ConditionalEdgeRouter<{
    InputSchema: typeof MessagesAnnotation;
    Nodes: "toolNode";
}> = (state) => {
    const lastMessage = state.messages.at(-1);

    // Check if it's an AIMessage before accessing tool_calls
    if (!lastMessage || !AIMessage.isInstance(lastMessage)) {
        return END;
    }

    // If the LLM makes a tool call, then perform an action
    if (lastMessage.tool_calls?.length) {
        return "toolNode";
    }

    // Otherwise, we stop (reply to the user)
    return END;
};

const agent = new StateGraph(MessagesAnnotation)
    .addNode("llmCall", llmCall)
    .addNode("toolNode", toolNode)
    .addEdge(START, "llmCall")
    .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
    .addEdge("toolNode", "llmCall")
    .compile();

// Invoke With Appropriate Ques
const appropriateResult = await agent.invoke({
    messages: [new HumanMessage("Add 3 and 4 and that multiplied by 4 and then it divided by 3.")],
});
for (const message of appropriateResult.messages) {
    console.log(`[${message.type}]: ${message.text}`);
}

// Invoke With InAppropriate Ques
const inAppropriateResult = await agent.invoke({
    messages: [new HumanMessage("what is time right now?")],
});
for (const message of inAppropriateResult.messages) {
    console.log(`[${message.type}]: ${message.text}`);
}