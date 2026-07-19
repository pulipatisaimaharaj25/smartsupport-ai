import streamlit as st
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
import os
import smtplib
from email.mime.text import MIMEText
import datetime

# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(page_title="SmartSupport AI", page_icon="🤖")
st.title("🤖 SmartSupport AI — Agentic Customer Support")
st.write("An Agentic AI that classifies, decides, and replies to customer tickets automatically.")

# -------------------------
# Secrets (set these in Streamlit Cloud "Secrets" settings, NOT in code)
# -------------------------
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
SENDER_EMAIL = st.secrets["SENDER_EMAIL"]
SENDER_APP_PASSWORD = st.secrets["SENDER_APP_PASSWORD"]

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)

POLICY_TEXT = """
1. REFUND POLICY
- Damaged product: Refund allowed within 10 days of delivery
- Wrong product delivered: Refund or replacement allowed within 7 days
- Change of mind: Refund allowed within 3 days, product must be unused
- Refund above Rs.5000: Escalate to human manager

2. REPLACEMENT POLICY
- Damaged product: Free replacement within 10 days
- Defective product: Free replacement within 15 days with proof

3. DELIVERY ISSUES
- Delayed delivery (more than 5 days): 10% discount coupon, auto-approve
- Lost package: Full refund or reshipment, auto-approve

4. GENERAL COMPLAINTS
- Rude staff behavior: Escalate to manager
- Quality complaint: Escalate to quality team

5. PRODUCT QUERIES
- Warranty questions: Standard warranty is 1 year, auto-answer
- Usage instructions: Redirect to manual, auto-answer
"""

class TicketState(TypedDict):
    customer_email: str
    user_input: str
    category: Optional[str]
    policy_decision: Optional[str]
    retries: int
    decision_status: Optional[str]
    final_answer: Optional[str]
    action_status: Optional[str]

def planner(state: TicketState):
    prompt = f"""Classify this customer message into ONE category:
    Refund Request / Replacement Request / Delivery Issue / General Complaint / Product Query
    Message: "{state['user_input']}"
    Reply with ONLY the category name."""
    response = llm.invoke(prompt)
    return {"category": response.content.strip(), "retries": state.get("retries", 0)}

def policy_tool(state: TicketState):
    prompt = f"""Use ONLY this policy to decide:
    {POLICY_TEXT}
    Customer message: "{state['user_input']}"
    Category: {state['category']}
    Reply EXACTLY in this format:
    Decision: <Approved/Rejected/Escalated>
    Reason: <one line reason>"""
    response = llm.invoke(prompt)
    return {"policy_decision": response.content.strip()}

def validator(state: TicketState):
    if "Decision:" in state["policy_decision"] and "Reason:" in state["policy_decision"]:
        return {"decision_status": "approved"}
    if state["retries"] >= 1:
        return {"decision_status": "stop"}
    return {"decision_status": "retry", "retries": state["retries"] + 1}

def action_node(state: TicketState):
    reply_prompt = f"""Write a short polite customer support email reply (under 60 words, no subject line):
    Decision: {state['policy_decision']}
    Customer message: "{state['user_input']}" """
    response = llm.invoke(reply_prompt)
    reply_body = response.content.strip()

    action_status = "Not attempted"
    try:
        msg = MIMEText(reply_body)
        msg["Subject"] = f"Re: Your {state['category']} Request"
        msg["From"] = SENDER_EMAIL
        msg["To"] = state["customer_email"]
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_APP_PASSWORD)
        server.sendmail(SENDER_EMAIL, state["customer_email"], msg.as_string())
        server.quit()
        action_status = "✅ Email sent successfully"
    except Exception as e:
        action_status = f"⚠️ Email not sent — {str(e)[:80]}"

    final_text = f"**Category:** {state['category']}\n\n**{state['policy_decision']}**\n\n**Action:** {action_status}\n\n**Email Body:**\n{reply_body}"
    return {"final_answer": final_text, "action_status": action_status}

@st.cache_resource
def build_agent():
    graph = StateGraph(TicketState)
    graph.add_node("Planner", planner)
    graph.add_node("PolicyTool", policy_tool)
    graph.add_node("Validator", validator)
    graph.add_node("Action", action_node)
    graph.set_entry_point("Planner")
    graph.add_edge("Planner", "PolicyTool")
    graph.add_edge("PolicyTool", "Validator")
    graph.add_conditional_edges("Validator", lambda s: s["decision_status"],
        {"approved": "Action", "retry": "Planner", "stop": "Action"})
    graph.add_edge("Action", END)
    return graph.compile()

support_agent = build_agent()

# -------------------------
# UI
# -------------------------
customer_email = st.text_input("Customer Email Address")
user_message = st.text_area("Customer Complaint / Ticket Message")

if st.button("Process Ticket"):
    if customer_email and user_message:
        with st.spinner("Agent is thinking..."):
            result = support_agent.invoke({
                "customer_email": customer_email,
                "user_input": user_message,
                "retries": 0
            })
        st.success("Done!")
        st.markdown(result["final_answer"])
    else:
        st.warning("Please fill both fields.")
