/**
 * Help modal component
 */

import React from 'react';
import { X, MessageCircle, Pill, Shield, Stethoscope, BookOpen } from 'lucide-react';

interface HelpModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 overflow-y-auto">
      {/* Backdrop */}
      <div
        className="fixed inset-0 bg-black bg-opacity-50 transition-opacity"
        onClick={onClose}
      />

      {/* Modal */}
      <div className="relative min-h-screen flex items-center justify-center p-4">
        <div className="relative bg-white rounded-2xl shadow-xl max-w-2xl w-full max-h-[80vh] flex flex-col">
          {/* Header */}
          <div className="flex-shrink-0 flex items-center justify-between px-6 py-4 border-b border-gray-200">
            <h2 className="text-xl font-semibold text-gray-900">
              How to Use Medical Intelligence
            </h2>
            <button
              onClick={onClose}
              className="p-2 text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg transition-colors"
            >
              <X className="w-5 h-5" />
            </button>
          </div>

          {/* Content */}
          <div className="flex-1 px-6 py-6 overflow-y-auto">
            <div className="space-y-6">
              {/* Overview */}
              <section>
                <h3 className="text-lg font-medium text-gray-900 mb-2">
                  Overview
                </h3>
                <p className="text-gray-600">
                  Medical Intelligence is an AI-powered assistant designed for
                  healthcare professionals. It provides accurate, referenced
                  information about medications, drug interactions, and clinical
                  decision support.
                </p>
              </section>

              {/* Capabilities */}
              <section>
                <h3 className="text-lg font-medium text-gray-900 mb-3">
                  Capabilities
                </h3>
                <div className="grid gap-4">
                  <CapabilityCard
                    icon={<Pill className="w-5 h-5" />}
                    title="Drug Information"
                    description="Indications, mechanism of action, pharmacokinetics, drug classes, and therapeutic uses."
                  />
                  <CapabilityCard
                    icon={<Shield className="w-5 h-5" />}
                    title="Drug Safety"
                    description="Drug-drug interactions, adverse effects, contraindications, and warnings."
                  />
                  <CapabilityCard
                    icon={<Stethoscope className="w-5 h-5" />}
                    title="Clinical Decision Support"
                    description="Dosing recommendations, therapeutic monitoring, and treatment guidelines."
                  />
                  <CapabilityCard
                    icon={<MessageCircle className="w-5 h-5" />}
                    title="Conversational Context"
                    description="Follow-up questions and contextual understanding within a session."
                  />
                </div>
              </section>

              {/* Tips */}
              <section>
                <h3 className="text-lg font-medium text-gray-900 mb-3">
                  Tips for Best Results
                </h3>
                <ul className="space-y-2 text-gray-600">
                  <li className="flex items-start space-x-2">
                    <span className="text-medical">•</span>
                    <span>Be specific with drug names (generic or brand)</span>
                  </li>
                  <li className="flex items-start space-x-2">
                    <span className="text-medical">•</span>
                    <span>Include relevant patient context when asking about dosing</span>
                  </li>
                  <li className="flex items-start space-x-2">
                    <span className="text-medical">•</span>
                    <span>Ask follow-up questions to get more details</span>
                  </li>
                  <li className="flex items-start space-x-2">
                    <span className="text-medical">•</span>
                    <span>Review citations for source verification</span>
                  </li>
                  <li className="flex items-start space-x-2">
                    <span className="text-medical">•</span>
                    <span>Start a new session when switching topics</span>
                  </li>
                </ul>
              </section>

              {/* Sources */}
              <section>
                <h3 className="text-lg font-medium text-gray-900 mb-3 flex items-center space-x-2">
                  <BookOpen className="w-5 h-5" />
                  <span>Information Sources</span>
                </h3>
                <p className="text-gray-600 mb-2">
                  Information is sourced from:
                </p>
                <ul className="space-y-1 text-gray-600">
                  <li>• FDA Drug Labels and Prescribing Information</li>
                  <li>• Drug Interaction Databases</li>
                  <li>• Clinical Guidelines</li>
                  <li>• Peer-reviewed Medical Literature</li>
                </ul>
              </section>

              {/* Disclaimer */}
              <section className="disclaimer">
                <strong>Important:</strong> This tool is for informational
                purposes only. It is not a substitute for professional medical
                judgment. Always verify critical information and consult
                appropriate references for clinical decision-making.
              </section>
            </div>
          </div>

          {/* Footer */}
          <div className="flex-shrink-0 px-6 py-4 border-t border-gray-200 bg-gray-50 rounded-b-2xl">
            <button
              onClick={onClose}
              className="w-full btn-primary"
            >
              Got it
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};

// Capability Card Component
interface CapabilityCardProps {
  icon: React.ReactNode;
  title: string;
  description: string;
}

const CapabilityCard: React.FC<CapabilityCardProps> = ({
  icon,
  title,
  description,
}) => (
  <div className="flex items-start space-x-3 p-3 bg-gray-50 rounded-lg">
    <div className="flex-shrink-0 w-10 h-10 bg-medical-light rounded-lg flex items-center justify-center text-medical">
      {icon}
    </div>
    <div>
      <h4 className="font-medium text-gray-900">{title}</h4>
      <p className="text-sm text-gray-600">{description}</p>
    </div>
  </div>
);
