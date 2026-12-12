from textblob import TextBlob

def analyze_sentiment(t):
    s=float(TextBlob(t).sentiment.polarity); return {'compound':s,'label':'positive' if s>.05 else 'negative' if s<-.05 else 'neutral'}
