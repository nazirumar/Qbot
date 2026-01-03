import asyncio
import pandas as pd
import numpy as np
from datetime import datetime
from pyquotex.config import credentials
from pyquotex.stable_api import Quotex

# ==================== CONFIGURATION ====================
TIMEFRAME = 60  # 1 minute in seconds
CANDLE_COUNT = 150  # Number of candles to fetch
TRADE_AMOUNT = 1500  # Trade amount in USD
SYMBOLS = [
    "EURUSD_otc",
    "GBPUSD_otc",
    "AUDUSD_otc",
    "USDJPY_otc",
    "USDCAD_otc",
    "AUDCAD_otc",
    "AUDJPY_otc",
    "EURJPY_otc",
    "GBPJPY_otc",
    "EURGBP_otc"
]

EXPIRY_SECONDS = 60

# Trend Detection Parameters
TREND_EMA_FAST = 20  # Fast EMA for trend
TREND_EMA_SLOW = 50  # Slow EMA for trend
TREND_LOOKBACK = 10  # Candles to confirm trend direction
MIN_TREND_STRENGTH = 0.5  # Minimum trend strength (0-1) - REDUCED from 0.7

# Key Level Detection Parameters
LOOKBACK_PERIOD = 100  # Candles to analyze for key levels
TOUCH_TOLERANCE = 0.002  # 0.2% tolerance - INCREASED from 0.15%
MIN_TOUCHES = 3  # Minimum touches to confirm a key level - REDUCED from 3
LEVEL_STRENGTH_THRESHOLD = 0.6  # Minimum strength score - REDUCED from 0.75

# Candlestick Pattern Parameters
MIN_ENGULFING_RATIO = 1.1  # REDUCED from 1.2 for more signals
MAX_WICK_RATIO = 0.4  # INCREASED from 0.3 to allow slightly larger wicks
MIN_BODY_SIZE = 0.0003  # REDUCED from 0.0005 (3 pips instead of 5)
MIN_HAMMER_RATIO = 1.8  # REDUCED from 2.0
MIN_STAR_RATIO = 2.0  # Body must be in top/bottom 1/3 of range
PIERCING_RATIO = 0.4  # REDUCED from 0.5 - must pierce at least 40%

# Trading Parameters
MIN_SIGNAL_STRENGTH = 0.70  # REDUCED from 0.85 - more lenient
MAX_TRADES_PER_HOUR = 8
COOLDOWN_MINUTES = 5

# ==================== TREND DETECTION ====================
def calculate_ema(data, period):
    """Calculate Exponential Moving Average"""
    return data.ewm(span=period, adjust=False).mean()

def detect_trend(df):
    """
    Detect the overall trend using:
    - EMA crossover (fast vs slow)
    - Price position relative to EMAs
    - Trend consistency over lookback period
    
    Returns: ('uptrend', strength) or ('downtrend', strength) or ('sideways', strength)
    """
    if len(df) < TREND_EMA_SLOW + TREND_LOOKBACK:
        return 'sideways', 0
    
    # Calculate EMAs
    df['ema_fast'] = calculate_ema(df['close'], TREND_EMA_FAST)
    df['ema_slow'] = calculate_ema(df['close'], TREND_EMA_SLOW)
    
    # Get recent data
    recent_df = df.tail(TREND_LOOKBACK)
    
    # Current trend based on EMA position
    current_fast = recent_df['ema_fast'].iloc[-1]
    current_slow = recent_df['ema_slow'].iloc[-1]
    current_price = recent_df['close'].iloc[-1]
    
    # Check EMA alignment
    if current_fast > current_slow and current_price > current_fast:
        current_trend = 'uptrend'
    elif current_fast < current_slow and current_price < current_fast:
        current_trend = 'downtrend'
    else:
        return 'sideways', 0
    
    # Calculate trend strength based on:
    # 1. Separation between EMAs
    # 2. Consistency of trend over lookback period
    # 3. Price momentum
    
    # 1. EMA separation (normalized)
    ema_separation = abs(current_fast - current_slow) / current_slow
    separation_score = min(ema_separation / 0.01, 1.0)  # 1% = max score
    
    # 2. Trend consistency
    consistent_candles = 0
    for i in range(len(recent_df)):
        fast = recent_df['ema_fast'].iloc[i]
        slow = recent_df['ema_slow'].iloc[i]
        
        if current_trend == 'uptrend' and fast > slow:
            consistent_candles += 1
        elif current_trend == 'downtrend' and fast < slow:
            consistent_candles += 1
    
    consistency_score = consistent_candles / TREND_LOOKBACK
    
    # 3. Price momentum (how strongly price is moving)
    price_change = (recent_df['close'].iloc[-1] - recent_df['close'].iloc[0]) / recent_df['close'].iloc[0]
    momentum_score = min(abs(price_change) / 0.01, 1.0)  # 1% move = max score
    
    # Combined trend strength
    strength = (separation_score * 0.3) + (consistency_score * 0.5) + (momentum_score * 0.2)
    
    return current_trend, strength

# ==================== KEY LEVEL DETECTION ====================
def identify_key_levels(df, lookback=LOOKBACK_PERIOD):
    """
    Identify strong support/resistance levels based on:
    - Multiple touches
    - Recent price action
    - Level strength
    """
    if len(df) < lookback:
        return []
    
    recent_df = df.tail(lookback).copy()
    highs = recent_df['high'].values
    lows = recent_df['low'].values
    closes = recent_df['close'].values
    
    # Find potential levels from swing highs and lows
    potential_levels = []
    
    # Add swing highs (resistance)
    for i in range(2, len(recent_df) - 2):
        if (highs[i] > highs[i-1] and highs[i] > highs[i-2] and 
            highs[i] > highs[i+1] and highs[i] > highs[i+2]):
            potential_levels.append({
                'price': highs[i],
                'type': 'resistance',
                'index': i
            })
    
    # Add swing lows (support)
    for i in range(2, len(recent_df) - 2):
        if (lows[i] < lows[i-1] and lows[i] < lows[i-2] and 
            lows[i] < lows[i+1] and lows[i] < lows[i+2]):
            potential_levels.append({
                'price': lows[i],
                'type': 'support',
                'index': i
            })
    
    # Cluster nearby levels
    clustered_levels = []
    for level in potential_levels:
        merged = False
        for cluster in clustered_levels:
            if abs(level['price'] - cluster['price']) / cluster['price'] < TOUCH_TOLERANCE:
                # Merge into existing cluster
                cluster['touches'] += 1
                cluster['price'] = (cluster['price'] + level['price']) / 2
                merged = True
                break
        
        if not merged:
            clustered_levels.append({
                'price': level['price'],
                'type': level['type'],
                'touches': 1
            })
    
    # Count additional touches and calculate strength
    key_levels = []
    for level in clustered_levels:
        level_price = level['price']
        touches = level['touches']
        
        # Count how many times price touched this level
        for i in range(len(recent_df)):
            high = highs[i]
            low = lows[i]
            
            # Check if candle touched the level
            tolerance = level_price * TOUCH_TOLERANCE
            if low <= level_price + tolerance and high >= level_price - tolerance:
                touches += 1
        
        # Calculate recency score (more recent = higher score)
        last_touch_index = 0
        for i in range(len(recent_df) - 1, -1, -1):
            high = highs[i]
            low = lows[i]
            tolerance = level_price * TOUCH_TOLERANCE
            
            if low <= level_price + tolerance and high >= level_price - tolerance:
                last_touch_index = i
                break
        
        recency_score = last_touch_index / len(recent_df)  # 0 to 1, higher = more recent
        
        # Calculate strength (touches + recency)
        touch_score = min(touches / 10, 1.0)  # Normalize to 0-1
        strength = (touch_score * 0.7) + (recency_score * 0.3)
        
        if touches >= MIN_TOUCHES and strength >= LEVEL_STRENGTH_THRESHOLD:
            key_levels.append({
                'price': level_price,
                'type': level['type'],
                'touches': touches,
                'strength': strength,
                'last_touch_index': last_touch_index
            })
    
    # Sort by strength
    key_levels.sort(key=lambda x: x['strength'], reverse=True)
    
    return key_levels

# ==================== CANDLESTICK PATTERN DETECTION ====================

def is_hammer(df, bullish=True):
    """
    Detect Hammer (bullish) or Hanging Man (bearish reversal from top)
    - Small body at top of range
    - Long lower shadow (2x body)
    - Little to no upper shadow
    """
    if len(df) < 1:
        return False, 0
    
    candle = df.iloc[-1]
    
    body = abs(candle['close'] - candle['open'])
    lower_shadow = min(candle['open'], candle['close']) - candle['low']
    upper_shadow = candle['high'] - max(candle['open'], candle['close'])
    total_range = candle['high'] - candle['low']
    
    if total_range == 0 or body == 0:
        return False, 0
    
    # Check minimum body size
    if body < MIN_BODY_SIZE:
        return False, 0
    
    # Lower shadow must be at least 2x the body
    if lower_shadow < body * MIN_HAMMER_RATIO:
        return False, 0
    
    # Upper shadow should be very small
    if upper_shadow > body * 0.5:
        return False, 0
    
    # Body should be in upper third of range
    body_position = (min(candle['open'], candle['close']) - candle['low']) / total_range
    if body_position < 0.6:
        return False, 0
    
    # For bullish hammer, prefer bullish candle (but not required)
    if bullish and candle['close'] < candle['open']:
        strength = 0.7  # Slightly weaker if bearish body
    else:
        strength = 0.9
    
    # Calculate strength based on shadow ratio
    shadow_ratio = lower_shadow / body
    strength *= min(shadow_ratio / 3, 1.0)  # Max at 3:1 ratio
    
    return True, strength

def is_shooting_star(df, bearish=True):
    """
    Detect Shooting Star (bearish) or Inverted Hammer (bullish reversal from bottom)
    - Small body at bottom of range
    - Long upper shadow (2x body)
    - Little to no lower shadow
    """
    if len(df) < 1:
        return False, 0
    
    candle = df.iloc[-1]
    
    body = abs(candle['close'] - candle['open'])
    lower_shadow = min(candle['open'], candle['close']) - candle['low']
    upper_shadow = candle['high'] - max(candle['open'], candle['close'])
    total_range = candle['high'] - candle['low']
    
    if total_range == 0 or body == 0:
        return False, 0
    
    # Check minimum body size
    if body < MIN_BODY_SIZE:
        return False, 0
    
    # Upper shadow must be at least 2x the body
    if upper_shadow < body * MIN_HAMMER_RATIO:
        return False, 0
    
    # Lower shadow should be very small
    if lower_shadow > body * 0.5:
        return False, 0
    
    # Body should be in lower third of range
    body_position = (max(candle['open'], candle['close']) - candle['low']) / total_range
    if body_position > 0.4:
        return False, 0
    
    # For bearish shooting star, prefer bearish candle
    if bearish and candle['close'] > candle['open']:
        strength = 0.7
    else:
        strength = 0.9
    
    shadow_ratio = upper_shadow / body
    strength *= min(shadow_ratio / 3, 1.0)
    
    return True, strength

def is_morning_star(df):
    """
    Detect Morning Star pattern (bullish reversal)
    - Three candles: bearish, small-bodied (star), bullish
    - Star gaps down, third candle closes well into first candle
    """
    if len(df) < 3:
        return False, 0
    
    first = df.iloc[-3]
    star = df.iloc[-2]
    third = df.iloc[-1]
    
    # First candle must be bearish
    first_body = abs(first['close'] - first['open'])
    if first['close'] >= first['open'] or first_body < MIN_BODY_SIZE:
        return False, 0
    
    # Star must have small body
    star_body = abs(star['close'] - star['open'])
    star_range = star['high'] - star['low']
    if star_range == 0:
        return False, 0
    
    if star_body / star_range > 0.3:  # Body should be small relative to range
        return False, 0
    
    # Third candle must be bullish
    third_body = abs(third['close'] - third['open'])
    if third['close'] <= third['open'] or third_body < MIN_BODY_SIZE:
        return False, 0
    
    # Third candle should close at least halfway into first candle
    penetration = (third['close'] - first['close']) / first_body
    if penetration < 0.5:
        return False, 0
    
    # Calculate strength
    strength = min(penetration, 1.0)
    strength *= min(third_body / first_body, 1.5) / 1.5  # Normalize
    
    return True, strength

def is_evening_star(df):
    """
    Detect Evening Star pattern (bearish reversal)
    - Three candles: bullish, small-bodied (star), bearish
    - Star gaps up, third candle closes well into first candle
    """
    if len(df) < 3:
        return False, 0
    
    first = df.iloc[-3]
    star = df.iloc[-2]
    third = df.iloc[-1]
    
    # First candle must be bullish
    first_body = abs(first['close'] - first['open'])
    if first['close'] <= first['open'] or first_body < MIN_BODY_SIZE:
        return False, 0
    
    # Star must have small body
    star_body = abs(star['close'] - star['open'])
    star_range = star['high'] - star['low']
    if star_range == 0:
        return False, 0
    
    if star_body / star_range > 0.3:
        return False, 0
    
    # Third candle must be bearish
    third_body = abs(third['close'] - third['open'])
    if third['close'] >= third['open'] or third_body < MIN_BODY_SIZE:
        return False, 0
    
    # Third candle should close at least halfway into first candle
    penetration = (first['close'] - third['close']) / first_body
    if penetration < 0.5:
        return False, 0
    
    strength = min(penetration, 1.0)
    strength *= min(third_body / first_body, 1.5) / 1.5
    
    return True, strength

def is_piercing_line(df):
    """
    Detect Piercing Line pattern (bullish reversal)
    - Two candles: bearish, then bullish
    - Bullish opens below previous low and closes above 50% of bearish body
    """
    if len(df) < 2:
        return False, 0
    
    prev = df.iloc[-2]
    curr = df.iloc[-1]
    
    # Previous must be bearish
    prev_body = abs(prev['close'] - prev['open'])
    if prev['close'] >= prev['open'] or prev_body < MIN_BODY_SIZE:
        return False, 0
    
    # Current must be bullish
    curr_body = abs(curr['close'] - curr['open'])
    if curr['close'] <= curr['open'] or curr_body < MIN_BODY_SIZE:
        return False, 0
    
    # Current should open below previous low (gap down)
    if curr['open'] >= prev['close']:
        return False, 0
    
    # Current should close above 50% of previous body
    midpoint = prev['open'] - (prev_body * 0.5)
    if curr['close'] < midpoint:
        return False, 0
    
    # Calculate penetration percentage
    penetration = (curr['close'] - prev['close']) / prev_body
    if penetration < PIERCING_RATIO:
        return False, 0
    
    strength = min(penetration, 1.0)
    
    return True, strength

def is_dark_cloud_cover(df):
    """
    Detect Dark Cloud Cover pattern (bearish reversal)
    - Two candles: bullish, then bearish
    - Bearish opens above previous high and closes below 50% of bullish body
    """
    if len(df) < 2:
        return False, 0
    
    prev = df.iloc[-2]
    curr = df.iloc[-1]
    
    # Previous must be bullish
    prev_body = abs(prev['close'] - prev['open'])
    if prev['close'] <= prev['open'] or prev_body < MIN_BODY_SIZE:
        return False, 0
    
    # Current must be bearish
    curr_body = abs(curr['close'] - curr['open'])
    if curr['close'] >= curr['open'] or curr_body < MIN_BODY_SIZE:
        return False, 0
    
    # Current should open above previous high (gap up)
    if curr['open'] <= prev['close']:
        return False, 0
    
    # Current should close below 50% of previous body
    midpoint = prev['open'] + (prev_body * 0.5)
    if curr['close'] > midpoint:
        return False, 0
    
    penetration = (prev['close'] - curr['close']) / prev_body
    if penetration < PIERCING_RATIO:
        return False, 0
    
    strength = min(penetration, 1.0)
    
    return True, strength

def is_three_white_soldiers(df):
    """
    Detect Three White Soldiers (strong bullish reversal)
    - Three consecutive bullish candles
    - Each opens within previous body and closes higher
    - Strong upward progression
    """
    if len(df) < 3:
        return False, 0
    
    first = df.iloc[-3]
    second = df.iloc[-2]
    third = df.iloc[-1]
    
    # All three must be bullish
    for candle in [first, second, third]:
        body = abs(candle['close'] - candle['open'])
        if candle['close'] <= candle['open'] or body < MIN_BODY_SIZE:
            return False, 0
    
    # Each candle should open within previous body
    if not (first['open'] < second['open'] < first['close']):
        return False, 0
    if not (second['open'] < third['open'] < second['close']):
        return False, 0
    
    # Each close should be progressively higher
    if not (first['close'] < second['close'] < third['close']):
        return False, 0
    
    # Wicks should be relatively small
    for candle in [first, second, third]:
        body = candle['close'] - candle['open']
        upper_wick = candle['high'] - candle['close']
        if upper_wick > body * 0.5:
            return False, 0
    
    # Calculate strength based on consistency
    avg_body = (abs(first['close'] - first['open']) + 
                abs(second['close'] - second['open']) + 
                abs(third['close'] - third['open'])) / 3
    
    strength = 0.95  # Strong pattern
    
    return True, strength

def is_three_black_crows(df):
    """
    Detect Three Black Crows (strong bearish reversal)
    - Three consecutive bearish candles
    - Each opens within previous body and closes lower
    - Strong downward progression
    """
    if len(df) < 3:
        return False, 0
    
    first = df.iloc[-3]
    second = df.iloc[-2]
    third = df.iloc[-1]
    
    # All three must be bearish
    for candle in [first, second, third]:
        body = abs(candle['close'] - candle['open'])
        if candle['close'] >= candle['open'] or body < MIN_BODY_SIZE:
            return False, 0
    
    # Each candle should open within previous body
    if not (first['close'] < second['open'] < first['open']):
        return False, 0
    if not (second['close'] < third['open'] < second['open']):
        return False, 0
    
    # Each close should be progressively lower
    if not (first['close'] > second['close'] > third['close']):
        return False, 0
    
    # Wicks should be relatively small
    for candle in [first, second, third]:
        body = candle['open'] - candle['close']
        lower_wick = candle['close'] - candle['low']
        if lower_wick > body * 0.5:
            return False, 0
    
    strength = 0.95  # Strong pattern
    
    return True, strength

def is_bullish_engulfing(df):
    """
    Detect bullish engulfing pattern:
    - Previous candle is bearish (red)
    - Current candle is bullish (green)
    - Current body completely engulfs previous body
    - Strong body with small wicks
    """
    if len(df) < 2:
        return False, 0
    
    prev = df.iloc[-2]
    curr = df.iloc[-1]
    
    # Previous candle must be bearish
    prev_body = abs(prev['close'] - prev['open'])
    if prev['close'] >= prev['open']:
        return False, 0
    
    # Current candle must be bullish
    curr_body = abs(curr['close'] - curr['open'])
    if curr['close'] <= curr['open']:
        return False, 0
    
    # Check minimum body size
    if curr_body < MIN_BODY_SIZE:
        return False, 0
    
    # Check engulfing (current opens below previous close and closes above previous open)
    if not (curr['open'] <= prev['close'] and curr['close'] >= prev['open']):
        return False, 0
    
    # Check body ratio
    if prev_body == 0:
        return False, 0
    
    body_ratio = curr_body / prev_body
    if body_ratio < MIN_ENGULFING_RATIO:
        return False, 0
    
    # Check wick size (smaller wicks = stronger pattern)
    curr_upper_wick = curr['high'] - curr['close']
    curr_lower_wick = curr['open'] - curr['low']
    total_wick = curr_upper_wick + curr_lower_wick
    
    wick_ratio = total_wick / curr_body if curr_body > 0 else 1
    if wick_ratio > MAX_WICK_RATIO:
        return False, 0
    
    # Calculate pattern strength (0-1)
    strength = min(1.0, (body_ratio - 1) / 2)  # Normalize engulfing ratio
    strength *= (1 - wick_ratio)  # Penalize large wicks
    
    return True, strength

def is_bearish_engulfing(df):
    """
    Detect bearish engulfing pattern:
    - Previous candle is bullish (green)
    - Current candle is bearish (red)
    - Current body completely engulfs previous body
    - Strong body with small wicks
    """
    if len(df) < 2:
        return False, 0
    
    prev = df.iloc[-2]
    curr = df.iloc[-1]
    
    # Previous candle must be bullish
    prev_body = abs(prev['close'] - prev['open'])
    if prev['close'] <= prev['open']:
        return False, 0
    
    # Current candle must be bearish
    curr_body = abs(curr['close'] - curr['open'])
    if curr['close'] >= curr['open']:
        return False, 0
    
    # Check minimum body size
    if curr_body < MIN_BODY_SIZE:
        return False, 0
    
    # Check engulfing (current opens above previous close and closes below previous open)
    if not (curr['open'] >= prev['close'] and curr['close'] <= prev['open']):
        return False, 0
    
    # Check body ratio
    if prev_body == 0:
        return False, 0
    
    body_ratio = curr_body / prev_body
    if body_ratio < MIN_ENGULFING_RATIO:
        return False, 0
    
    # Check wick size
    curr_upper_wick = curr['high'] - curr['open']
    curr_lower_wick = curr['close'] - curr['low']
    total_wick = curr_upper_wick + curr_lower_wick
    
    wick_ratio = total_wick / curr_body if curr_body > 0 else 1
    if wick_ratio > MAX_WICK_RATIO:
        return False, 0
    
    # Calculate pattern strength
    strength = min(1.0, (body_ratio - 1) / 2)
    strength *= (1 - wick_ratio)
    
    return True, strength

def detect_all_bullish_patterns(df):
    """
    Detect all bullish reversal patterns and return the strongest one
    Returns: (pattern_name, strength) or (None, 0)
    """
    patterns = []
    
    # Check all bullish patterns
    is_bull_eng, eng_str = is_bullish_engulfing(df)
    if is_bull_eng:
        patterns.append(('Bullish Engulfing', eng_str))
    
    is_ham, ham_str = is_hammer(df, bullish=True)
    if is_ham:
        patterns.append(('Hammer', ham_str))
    
    is_morn, morn_str = is_morning_star(df)
    if is_morn:
        patterns.append(('Morning Star', morn_str))
    
    is_pier, pier_str = is_piercing_line(df)
    if is_pier:
        patterns.append(('Piercing Line', pier_str))
    
    is_soldiers, sold_str = is_three_white_soldiers(df)
    if is_soldiers:
        patterns.append(('Three White Soldiers', sold_str))
    
    # Return strongest pattern
    if patterns:
        patterns.sort(key=lambda x: x[1], reverse=True)
        return patterns[0]
    
    return None, 0

def detect_all_bearish_patterns(df):
    """
    Detect all bearish reversal patterns and return the strongest one
    Returns: (pattern_name, strength) or (None, 0)
    """
    patterns = []
    
    # Check all bearish patterns
    is_bear_eng, eng_str = is_bearish_engulfing(df)
    if is_bear_eng:
        patterns.append(('Bearish Engulfing', eng_str))
    
    is_shoot, shoot_str = is_shooting_star(df, bearish=True)
    if is_shoot:
        patterns.append(('Shooting Star', shoot_str))
    
    is_eve, eve_str = is_evening_star(df)
    if is_eve:
        patterns.append(('Evening Star', eve_str))
    
    is_dark, dark_str = is_dark_cloud_cover(df)
    if is_dark:
        patterns.append(('Dark Cloud Cover', dark_str))
    
    is_crows, crow_str = is_three_black_crows(df)
    if is_crows:
        patterns.append(('Three Black Crows', crow_str))
    
    # Return strongest pattern
    if patterns:
        patterns.sort(key=lambda x: x[1], reverse=True)
        return patterns[0]
    
    return None, 0

# ==================== SIGNAL GENERATION ====================
def generate_signals(df):
    """
    Generate trading signals based on:
    1. Identify overall trend direction
    2. Detect ANY bullish/bearish reversal pattern at key levels
    3. Pattern occurs AT a strong support/resistance level
    4. **ONLY trade WITH the trend, never against it**
    """
    if len(df) < LOOKBACK_PERIOD:
        return None, 0, "insufficient_data", None, None, 0, None
    
    # Step 1: Detect trend
    trend_direction, trend_strength = detect_trend(df)
    
    # Require strong trend
    if trend_strength < MIN_TREND_STRENGTH:
        return None, 0, "weak_trend", None, trend_direction, trend_strength, None
    
    # Step 2: Identify key levels
    key_levels = identify_key_levels(df)
    if not key_levels:
        return None, 0, "no_key_levels", None, trend_direction, trend_strength, None
    
    current_price = df['close'].iloc[-1]
    
    # Step 3: Detect all reversal patterns
    bullish_pattern, bull_strength = detect_all_bullish_patterns(df)
    bearish_pattern, bear_strength = detect_all_bearish_patterns(df)
    
    # Step 4: Match pattern with trend and key level
    signal = None
    strength = 0
    matched_level = None
    detected_pattern = None
    
    for level in key_levels:
        level_price = level['price']
        distance = abs(current_price - level_price) / level_price
        
        # Price must be very close to the level
        if distance < TOUCH_TOLERANCE * 2.0:  # INCREASED tolerance zone
            # **ONLY TRADE WITH THE TREND**
            
            # UPTREND: Only take bullish patterns at support (pullback entry)
            if trend_direction == 'uptrend' and bullish_pattern and level['type'] == 'support':
                signal = 'call'
                # Combine pattern strength + level strength + trend strength
                strength = (bull_strength * 0.4) + (level['strength'] * 0.3) + (trend_strength * 0.3)
                matched_level = level
                detected_pattern = bullish_pattern
                break
            
            # DOWNTREND: Only take bearish patterns at resistance (pullback entry)
            elif trend_direction == 'downtrend' and bearish_pattern and level['type'] == 'resistance':
                signal = 'put'
                strength = (bear_strength * 0.4) + (level['strength'] * 0.3) + (trend_strength * 0.3)
                matched_level = level
                detected_pattern = bearish_pattern
                break
    
    return signal, strength, "trend_following_reversal", matched_level, trend_direction, trend_strength, detected_pattern

# ==================== QUOTEX API FUNCTIONS ====================
async def get_candles(client, symbol):
    try:
        candles = await client.get_candle_v2(symbol, TIMEFRAME)
        if not candles or len(candles) < 50:
            return None

        candles = candles[-CANDLE_COUNT:] if len(candles) > CANDLE_COUNT else candles
        df = pd.DataFrame(candles)

        if 'time' not in df.columns and 'timestamp' in df.columns:
            df['time'] = pd.to_datetime(df['timestamp'], unit='s')
        elif 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], unit='s')

        required_cols = ['open', 'high', 'low', 'close']
        for col in required_cols:
            if col not in df.columns:
                print(f"❌ Missing column {col} in candle data for {symbol}")
                return None

        return df
    except Exception as e:
        print(f"❌ Error fetching candles for {symbol}: {e}")
        return None

async def execute_trade(client, symbol, direction, amount):
    try:
        status, buy_info = await client.buy(amount, symbol, direction, EXPIRY_SECONDS)
        if status:
            print(f"✅ Trade executed: {direction.upper()} on {symbol}")
            print(f"💰 Amount: ${amount} | Time: {datetime.now().strftime('%H:%M:%S')}")
            return True, buy_info
        else:
            print(f"❌ Trade failed: {buy_info}")
            return False, None
    except Exception as e:
        print(f"❌ Error executing trade: {e}")
        return False, None

# ==================== MAIN BOT LOGIC ====================
class TrendFollowingEngulfingBot:
    def __init__(self, client):
        self.client = client
        self.trade_history = []
        self.last_trade_time = {}
        self.signal_count = 0
        self.trade_count = 0
        self.active_trade = False
        self.wins = 0
        self.losses = 0
        self.total_profit = 0.0
        self.current_trade_amount = 0

    def can_trade(self, symbol):
        now = datetime.now()
        if symbol in self.last_trade_time:
            elapsed = (now - self.last_trade_time[symbol]).total_seconds() / 60
            if elapsed < COOLDOWN_MINUTES:
                return False

        recent_trades = [t for t in self.trade_history if (now - t['time']).total_seconds() < 3600]
        if len(recent_trades) >= MAX_TRADES_PER_HOUR:
            return False

        return True

    async def analyze_symbol(self, symbol):
        df = await get_candles(self.client, symbol)
        if df is None or len(df) < LOOKBACK_PERIOD:
            return None

        signal, strength, strategy, level, trend_dir, trend_str, pattern = generate_signals(df)

        if signal and strength >= MIN_SIGNAL_STRENGTH and level and pattern:
            self.signal_count += 1
            return {
                'symbol': symbol,
                'signal': signal,
                'strength': strength,
                'strategy': strategy,
                'price': df['close'].iloc[-1],
                'level_price': level['price'],
                'level_type': level['type'],
                'level_touches': level['touches'],
                'level_strength': level['strength'],
                'trend_direction': trend_dir,
                'trend_strength': trend_str,
                'pattern': pattern
            }
        return None

    def print_statistics(self):
        total_trades = self.wins + self.losses
        win_rate = (self.wins / total_trades * 100) if total_trades > 0 else 0
        
        print("\n" + "=" * 70)
        print("📊 TRADING STATISTICS")
        print("=" * 70)
        print(f"✅ Wins: {self.wins}")
        print(f"❌ Losses: {self.losses}")
        print(f"📈 Win Rate: {win_rate:.1f}%")
        print(f"💰 Total P&L: ${self.total_profit:.2f}")
        print(f"🎯 Total Signals: {self.signal_count}")
        print(f"📊 Total Trades: {self.trade_count}")
        print("=" * 70 + "\n")

    async def check_and_update_result(self, trade_index, trade_info):
        try:
            await asyncio.sleep(EXPIRY_SECONDS + 3)
            
            trade_id = None
            if isinstance(trade_info, dict):
                trade_id = trade_info.get('id') or trade_info.get('trade_id')
            
            print(f"\n⏳ Checking trade result...")
            
            is_win = None
            if trade_id:
                try:
                    is_win = await self.client.check_win(trade_id)
                except Exception as e:
                    print(f"⚠️ Error checking win status: {e}")
            
            payout_rate = 0.85
            
            if is_win is True:
                profit = self.current_trade_amount * payout_rate
                self.wins += 1
                self.total_profit += profit
                result_emoji = "✅ WIN"
                result_text = f"+${profit:.2f}"
                self.trade_history[trade_index]['result'] = 'win'
                self.trade_history[trade_index]['profit'] = profit
            elif is_win is False:
                loss = -self.current_trade_amount
                self.losses += 1
                self.total_profit += loss
                result_emoji = "❌ LOSS"
                result_text = f"-${abs(loss):.2f}"
                self.trade_history[trade_index]['result'] = 'loss'
                self.trade_history[trade_index]['profit'] = loss
            else:
                result_emoji = "⚠️ UNKNOWN"
                result_text = "Result unavailable"
                self.trade_history[trade_index]['result'] = 'unknown'
                self.trade_history[trade_index]['profit'] = 0
            
            print(f"\n{'='*70}")
            print(f"{result_emoji} - {result_text}")
            print(f"Symbol: {self.trade_history[trade_index]['symbol']}")
            print(f"Direction: {self.trade_history[trade_index]['signal'].upper()}")
            print(f"Amount: ${self.trade_history[trade_index]['amount']}")
            print(f"{'='*70}")
            
            self.print_statistics()
            
        except Exception as e:
            print(f"❌ Error checking result: {e}")
            self.trade_history[trade_index]['result'] = 'error'

    async def run(self):
        print("=" * 70)
        print("🚀 MULTI-PATTERN TREND-FOLLOWING BOT STARTED")
        print("=" * 70)
        print(f"📊 Strategy: Multiple Reversal Patterns WITH THE TREND at Key Levels")
        print(f"🕯️ Patterns Detected:")
        print(f"   • Bullish: Engulfing, Hammer, Morning Star, Piercing Line, 3 White Soldiers")
        print(f"   • Bearish: Engulfing, Shooting Star, Evening Star, Dark Cloud, 3 Black Crows")
        print(f"📈 Trend Detection: EMA {TREND_EMA_FAST}/{TREND_EMA_SLOW} | Min Strength: {MIN_TREND_STRENGTH*100}%")
        print(f"⏱️ Timeframe: {TIMEFRAME}s (1 minute)")
        print(f"💰 Trade Amount: ${TRADE_AMOUNT}")
        print(f"📈 Symbols: {len(SYMBOLS)} pairs")
        print(f"🎯 Min Touches: {MIN_TOUCHES} | Level Strength: {LEVEL_STRENGTH_THRESHOLD*100}%")
        print(f"💪 Min Signal Strength: {MIN_SIGNAL_STRENGTH*100}%")
        print(f"🔥 Max Trades/Hour: {MAX_TRADES_PER_HOUR} | Cooldown: {COOLDOWN_MINUTES}min")
        print(f"⚠️ ONLY TRADES WITH THE TREND - NO COUNTER-TREND TRADES!")
        print(f"✅ OPTIMIZED PARAMETERS - More signals without sacrificing quality")
        print("=" * 70)

        scan_count = 0
        while True:
            try:
                scan_count += 1

                if self.active_trade and self.trade_history:
                    last_trade_time = self.trade_history[-1]['time']
                    elapsed = (datetime.now() - last_trade_time).total_seconds()
                    if elapsed >= TIMEFRAME + 5:
                        self.active_trade = False

                status_icon = "🔴" if self.active_trade else "🟢"
                current_time = datetime.now().strftime('%H:%M:%S')
                print(f"\n{status_icon} Scan #{scan_count} at {current_time} | Signals: {self.signal_count} | Trades: {self.trade_count}")
                
                # Debug info every 10 scans
                if scan_count % 10 == 0:
                    print(f"   💡 Scanning {len(SYMBOLS)} symbols for opportunities...")
                    print(f"   📊 Looking for: Trend strength >{MIN_TREND_STRENGTH*100}%, Level strength >{LEVEL_STRENGTH_THRESHOLD*100}%")

                if self.active_trade:
                    print(f"⏳ Waiting for current trade to complete...")
                    await asyncio.sleep(5)
                    continue

                all_signals = []
                for symbol in SYMBOLS:
                    if not self.can_trade(symbol):
                        continue
                    result = await self.analyze_symbol(symbol)
                    if result:
                        all_signals.append(result)

                if all_signals and not self.active_trade:
                    all_signals.sort(key=lambda x: x['strength'], reverse=True)
                    best_signal = all_signals[0]

                    # Determine trend emoji
                    trend_emoji = "📈" if best_signal['trend_direction'] == 'uptrend' else "📉"
                    
                    print(f"\n🎯 REVERSAL PATTERN DETECTED AT KEY LEVEL!")
                    print(f"📍 Symbol: {best_signal['symbol']}")
                    print(f"🕯️ Pattern: {best_signal['pattern']} ⭐")
                    print(f"{trend_emoji} Trend: {best_signal['trend_direction'].upper()} (Strength: {best_signal['trend_strength']:.2%})")
                    print(f"📈 Direction: {best_signal['signal'].upper()} (Trading WITH trend)")
                    print(f"💪 Signal Strength: {best_signal['strength']:.2%}")
                    print(f"💵 Current Price: {best_signal['price']:.5f}")
                    print(f"🎚️ Key Level: {best_signal['level_price']:.5f} ({best_signal['level_type'].upper()})")
                    print(f"👆 Level Touches: {best_signal['level_touches']}")
                    print(f"🔥 Level Strength: {best_signal['level_strength']:.2%}")

                    success, trade_info = await execute_trade(
                        self.client,
                        best_signal['symbol'],
                        best_signal['signal'],
                        TRADE_AMOUNT
                    )

                    if success:
                        self.trade_count += 1
                        self.active_trade = True
                        self.current_trade_amount = TRADE_AMOUNT
                        self.last_trade_time[best_signal['symbol']] = datetime.now()
                        
                        trade_record = {
                            'time': datetime.now(),
                            'symbol': best_signal['symbol'],
                            'signal': best_signal['signal'],
                            'strength': best_signal['strength'],
                            'strategy': best_signal['strategy'],
                            'price': best_signal['price'],
                            'amount': TRADE_AMOUNT,
                            'trend_direction': best_signal['trend_direction'],
                            'trend_strength': best_signal['trend_strength'],
                            'pattern': best_signal['pattern'],
                            'trade_info': trade_info,
                            'result': None
                        }
                        self.trade_history.append(trade_record)
                        
                        print(f"\n🔒 Trade active - Waiting {TIMEFRAME}s before next trade")
                        
                        asyncio.create_task(self.check_and_update_result(len(self.trade_history) - 1, trade_info))

                await asyncio.sleep(5)

            except KeyboardInterrupt:
                print("\n\n🛑 Bot stopped by user")
                print(f"\n{'='*70}")
                print("📊 FINAL TRADING SUMMARY")
                print(f"{'='*70}")
                print(f"✅ Wins: {self.wins}")
                print(f"❌ Losses: {self.losses}")
                total_trades = self.wins + self.losses
                win_rate = (self.wins / total_trades * 100) if total_trades > 0 else 0
                print(f"📈 Win Rate: {win_rate:.1f}%")
                print(f"💰 Total P&L: ${self.total_profit:.2f}")
                print(f"🎯 Total Signals Detected: {self.signal_count}")
                print(f"📊 Total Trades Executed: {self.trade_count}")
                print(f"{'='*70}\n")
                break
            except Exception as e:
                print(f"\n❌ Error in main loop: {e}")
                await asyncio.sleep(5)

# ==================== MAIN ENTRY POINT ====================
async def main():
    email, password = credentials()
    client = Quotex(email=email, password=password, lang="pt")

    print("🔐 Connecting to Quotex...")
    check, reason = await client.connect()
    if not check:
        print(f"❌ Connection failed: {reason}")
        return

    print("✅ Connected successfully!")
    balance = await client.get_balance()
    print(f"💵 Balance: ${balance:.2f}")

    bot = TrendFollowingEngulfingBot(client)
    await bot.run()

if __name__ == "__main__":
    asyncio.run(main())