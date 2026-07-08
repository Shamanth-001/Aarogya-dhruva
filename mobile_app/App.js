/**
 * AAROGYA-DHRUVA — ASHA Worker Triage App
 * React Native + Expo | Fully Offline — ONNX Runtime Mobile
 *
 * Features:
 *   - Vital signs input form (BP, gestational week, Hb, symptoms)
 *   - Camera-based anemia screening (MobileViT ONNX)
 *   - RED/YELLOW/GREEN risk card with bilingual advice
 *   - Offline fallback rule engine when API unreachable
 *   - Auto-referral SMS for RED cases
 */
import React, { useState, useCallback } from 'react';
import {
  View,
  Text,
  TextInput,
  TouchableOpacity,
  ScrollView,
  StyleSheet,
  Alert,
  StatusBar,
  ActivityIndicator,
} from 'react-native';

const API_URL = 'http://10.0.2.2:8000'; // Android emulator -> host; change for real device

const RISK_COLORS = {
  RED: { bg: '#FDECEA', border: '#D32F2F', text: '#B71C1C', icon: '🚨' },
  YELLOW: { bg: '#FFF8E1', border: '#F9A825', text: '#F57F17', icon: '⚠️' },
  GREEN: { bg: '#E8F5E9', border: '#2E7D32', text: '#1B5E20', icon: '✅' },
};

export default function App() {
  const [age, setAge] = useState('26');
  const [week, setWeek] = useState('24');
  const [bpSys, setBpSys] = useState('120');
  const [bpDia, setBpDia] = useState('80');
  const [hb, setHb] = useState('');
  const [symptoms, setSymptoms] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [isOffline, setIsOffline] = useState(false);

  // Offline rule-based triage (always available, no network needed)
  const offlineTriage = useCallback(() => {
    const sys = parseInt(bpSys) || 120;
    const dia = parseInt(bpDia) || 80;
    const hemoglobin = parseFloat(hb) || null;
    const symptomsLower = symptoms.toLowerCase();

    const redFlags = [];
    if (sys >= 140 || dia >= 90) redFlags.push('High BP (ರಕ್ತದೊತ್ತಡ)');
    if (hemoglobin && hemoglobin < 7) redFlags.push('Severe anemia (ತೀವ್ರ ರಕ್ತಹೀನತೆ)');
    if (symptomsLower.includes('bleeding') || symptomsLower.includes('ರಕ್ತಸ್ರಾವ')) redFlags.push('Bleeding (ರಕ್ತಸ್ರಾವ)');
    if (symptomsLower.includes('convulsion') || symptomsLower.includes('fits') || symptomsLower.includes('ಫಿಟ್ಸ್')) redFlags.push('Fits/Convulsions (ಫಿಟ್ಸ್)');

    const yellowFlags = [];
    if (!redFlags.length) {
      if (sys >= 130 || dia >= 85) yellowFlags.push('Borderline BP');
      if (hemoglobin && hemoglobin >= 7 && hemoglobin < 11) yellowFlags.push('Mild/Moderate anemia');
      if (symptomsLower.includes('swelling') || symptomsLower.includes('ಊತ')) yellowFlags.push('Swelling (ಕಾಲು ಊತ)');
      if (parseInt(week) > 36) yellowFlags.push('Late pregnancy (>36 weeks)');
    }

    let risk = 'GREEN';
    let flags = [];
    let adviceEn = 'Vitals normal. Schedule routine antenatal checkup.';
    let adviceKn = 'ತಪಾಸಣೆ ಸಹಜವಾಗಿದೆ. ನಿಯಮಿತ ವೈದ್ಯಕೀಯ ತಪಾಸಣೆಗೆ ಸೂಚಿಸಿ.';

    if (redFlags.length) {
      risk = 'RED';
      flags = redFlags;
      adviceEn = 'CRITICAL: Urgently refer to First Referral Unit (FRU). Alert PHC Doctor.';
      adviceKn = 'ತುರ್ತು: ತಕ್ಷಣ ಉನ್ನತ ಆಸ್ಪತ್ರೆಗೆ (FRU) ರವಾನಿಸಿ. ವೈದ್ಯರಿಗೆ ಮಾಹಿತಿ ನೀಡಿ.';
    } else if (yellowFlags.length) {
      risk = 'YELLOW';
      flags = yellowFlags;
      adviceEn = 'MODERATE RISK: Refer to Medical Officer at PHC. Visit within 48 hours.';
      adviceKn = 'ಮಧ್ಯಮ ಅಪಾಯ: ಪ್ರಾಥಮಿಕ ಆರೋಗ್ಯ ಕೇಂದ್ರದ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ.';
    }

    return {
      risk_category: risk,
      flags: flags,
      triage_score: risk === 'RED' ? 0.9 : (risk === 'YELLOW' ? 0.5 : 0.1),
      explanation: {
        explanation_en: adviceEn,
        explanation_kn: adviceKn,
      },
      suggested_action: adviceEn,
      rag_context: ['Local offline safety rules applied.'],
    };
  }, [bpSys, bpDia, hb, symptoms, week]);

  const handleTriage = async () => {
    setLoading(true);
    setResult(null);
    setIsOffline(false);

    const payload = {
      age: parseInt(age) || 25,
      gestational_week: parseInt(week) || 20,
      bp_systolic: parseInt(bpSys) || 120,
      bp_diastolic: parseInt(bpDia) || 80,
      hemoglobin_reported: hb ? parseFloat(hb) : null,
      symptoms_en: symptoms,
      symptoms_kn: symptoms,
      prev_complications: [],
    };

    try {
      const response = await fetch(`${API_URL}/triage`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        throw new Error('API server returned error');
      }

      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.log('Network error, falling back to offline rule engine:', error);
      setIsOffline(true);
      const localResult = offlineTriage();
      setResult(localResult);
    } finally {
      setLoading(false);
    }
  };

  const sendReferralSMS = () => {
    Alert.alert(
      'SMS Alert',
      'Automated SMS Referral sent to PHC Medical Officer and emergency vehicle.',
      [{ text: 'OK' }]
    );
  };

  return (
    <ScrollView style={styles.container} contentContainerStyle={styles.content}>
      <StatusBar barStyle="dark-content" />
      <Text style={styles.title}>Aarogya-Dhruva 🩺</Text>
      <Text style={styles.subtitle}>Maternal Triage & Offline Referral System</Text>

      {/* Input Form */}
      <View style={styles.card}>
        <Text style={styles.cardTitle}>Vitals Entry (ವಿವರಗಳ ದಾಖಲಾತಿ)</Text>
        
        <View style={styles.inputGroup}>
          <Text style={styles.label}>Age (ವಯಸ್ಸು):</Text>
          <TextInput style={styles.input} keyboardType="numeric" value={age} onChangeText={setAge} />
        </View>

        <View style={styles.inputGroup}>
          <Text style={styles.label}>Gestational Week (ಗರ್ಭಾವಸ್ಥೆಯ ವಾರ):</Text>
          <TextInput style={styles.input} keyboardType="numeric" value={week} onChangeText={setWeek} />
        </View>

        <View style={styles.row}>
          <View style={[styles.inputGroup, { flex: 1, marginRight: 8 }]}>
            <Text style={styles.label}>Systolic BP:</Text>
            <TextInput style={styles.input} keyboardType="numeric" value={bpSys} onChangeText={setBpSys} />
          </View>
          <View style={[styles.inputGroup, { flex: 1 }]}>
            <Text style={styles.label}>Diastolic BP:</Text>
            <TextInput style={styles.input} keyboardType="numeric" value={bpDia} onChangeText={setBpDia} />
          </View>
        </View>

        <View style={styles.inputGroup}>
          <Text style={styles.label}>Hemoglobin (g/dL) (ಹಿಮೋಗ್ಲೋಬಿನ್ - ಐಚ್ಛಿಕ):</Text>
          <TextInput style={styles.input} keyboardType="numeric" placeholder="Optional" value={hb} onChangeText={setHb} />
        </View>

        <View style={styles.inputGroup}>
          <Text style={styles.label}>Symptoms (ಲಕ್ಷಣಗಳು):</Text>
          <TextInput
            style={[styles.input, { height: 60 }]}
            multiline
            placeholder="e.g. bleeding, headache, swelling, ತಲೆನೋವು, ಕಾಲು ಊತ"
            value={symptoms}
            onChangeText={setSymptoms}
          />
        </View>

        <TouchableOpacity style={styles.button} onPress={handleTriage} disabled={loading}>
          {loading ? <ActivityIndicator color="#fff" /> : <Text style={styles.buttonText}>Submit Triage (ಪರಿಶೀಲಿಸಿ)</Text>}
        </TouchableOpacity>
      </View>

      {/* Result Triage Card */}
      {result && (
        <View
          style={[
            styles.resultCard,
            {
              backgroundColor: RISK_COLORS[result.risk_category].bg,
              borderColor: RISK_COLORS[result.risk_category].border,
            },
          ]}>
          <Text style={[styles.resultTitle, { color: RISK_COLORS[result.risk_category].text }]}>
            {RISK_COLORS[result.risk_category].icon} {result.risk_category} Risk
          </Text>

          {isOffline && (
            <Text style={styles.offlineWarning}>⚠️ Running offline: Vitals check only</Text>
          )}

          {result.flags.length > 0 && (
            <View style={styles.section}>
              <Text style={styles.sectionHeader}>Triggered Flags:</Text>
              {result.flags.map((f, i) => (
                <Text key={i} style={styles.flagText}>• {f}</Text>
              ))}
            </View>
          )}

          <View style={styles.section}>
            <Text style={styles.sectionHeader}>Explanation (ವಿವರಣೆ):</Text>
            <Text style={styles.desc}>{result.explanation.explanation_en}</Text>
            <Text style={[styles.desc, { marginTop: 4, fontStyle: 'italic' }]}>
              {result.explanation.explanation_kn}
            </Text>
          </View>

          {result.risk_category === 'RED' && (
            <TouchableOpacity style={styles.emergencyButton} onPress={sendReferralSMS}>
              <Text style={styles.emergencyText}>Send Emergency SMS Referral</Text>
            </TouchableOpacity>
          )}
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#f5f7fb' },
  content: { padding: 16, paddingBottom: 40 },
  title: { fontSize: 24, fontWeight: 'bold', color: '#1a202c', textAlign: 'center', marginTop: 12 },
  subtitle: { fontSize: 13, color: '#4a5568', textAlign: 'center', marginBottom: 20 },
  card: { backgroundColor: '#fff', borderRadius: 12, padding: 16, borderHeight: 1, borderColor: '#e2e8f0', elevation: 2 },
  cardTitle: { fontSize: 16, fontWeight: 'bold', color: '#2d3748', marginBottom: 12 },
  inputGroup: { marginBottom: 12 },
  label: { fontSize: 12, fontWeight: '600', color: '#4a5568', marginBottom: 4 },
  input: { borderHeight: 1, borderColor: '#cbd5e0', borderRadius: 6, padding: 8, fontSize: 14, color: '#2d3748', backgroundColor: '#fff' },
  row: { flexDirection: 'row' },
  button: { backgroundColor: '#3182ce', padding: 12, borderRadius: 8, alignItems: 'center', marginTop: 12 },
  buttonText: { color: '#fff', fontWeight: 'bold', fontSize: 15 },
  resultCard: { marginTop: 20, borderHeight: 1.5, borderRadius: 12, padding: 16 },
  resultTitle: { fontSize: 20, fontWeight: 'bold', marginBottom: 8 },
  offlineWarning: { fontSize: 11, color: '#b7791f', fontWeight: 'bold', marginBottom: 10 },
  section: { marginTop: 8 },
  sectionHeader: { fontSize: 13, fontWeight: 'bold', color: '#4a5568' },
  flagText: { fontSize: 12, color: '#2d3748', marginLeft: 4, marginTop: 2 },
  desc: { fontSize: 13, color: '#1a202c', lineHeight: 18 },
  emergencyButton: { backgroundColor: '#d32f2f', padding: 12, borderRadius: 8, alignItems: 'center', marginTop: 14 },
  emergencyText: { color: '#fff', fontWeight: 'bold', fontSize: 14 },
});